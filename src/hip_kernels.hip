#include "hip_kernels.hpp"
#include "iq_tables.hpp"
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>

namespace rq {

static constexpr int WARP = 32; // RDNA4 gfx1201 wave32

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float d_fp16_to_fp32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, 2);
    return __half2float(hh);
}

__device__ __forceinline__ float d_bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ void d_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// ============================================================================
// RDNA4 IQ Quantization Helpers (SWAR bytewise sign negation + native sdot4)
// ============================================================================

__device__ __constant__ int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ int32_t d_sdot4(int32_t a, int32_t b, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
}

// Carry-free bytewise negation for IQ grids whose bytes are guaranteed non-zero in [1, 62]
__device__ __forceinline__ int32_t d_hip_apply_iq_signs4(uint32_t grid, uint32_t s4) {
    uint32_t s_bit = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    uint32_t mask  = s_bit * 0xFFu;
    return (int32_t)((grid ^ mask) + s_bit);
}

__device__ __forceinline__ uint32_t d_unpack_ksigns_u8(uint8_t v) {
    uint32_t p = __popc((uint32_t)v) & 1u;
    return (uint32_t)v ^ (p << 7);
}

__device__ __forceinline__ bool d_is_iq_type(uint32_t t) {
    return t == (uint32_t)GGMLType::IQ2_XXS ||
           t == (uint32_t)GGMLType::IQ2_XS  ||
           t == (uint32_t)GGMLType::IQ2_S   ||
           t == (uint32_t)GGMLType::IQ3_XXS ||
           t == (uint32_t)GGMLType::IQ3_S   ||
           t == (uint32_t)GGMLType::IQ1_S   ||
           t == (uint32_t)GGMLType::IQ1_M   ||
           t == (uint32_t)GGMLType::IQ4_XS;
}

// Decode 8 signed int8 weights (packed as w0, w1) + combined scale for lane (ib32 = lane>>2, l = lane&3).
// For IQ1_S / IQ1_M, w0/w1 are in {0, 1, 2} and out_delta is non-zero (else 0.0f).
__device__ __forceinline__ void d_decode_iq_lane8(
    uint32_t wtype, const void* row_ptr, int b, int ib32, int l,
    int32_t& w0, int32_t& w1, float& scale, float& delta) {
    delta = 0.0f;
    if (wtype == (uint32_t)GGMLType::IQ3_S) {
        const block_iq3_s* blk = reinterpret_cast<const block_iq3_s*>(row_ptr) + b;
        uint32_t qh = blk->qh[ib32];
        uint32_t i0 = blk->qs[8 * ib32 + 2 * l + 0] | ((qh << (8 - 2 * l)) & 256u);
        uint32_t i1 = blk->qs[8 * ib32 + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);
        uint32_t s8 = blk->signs[4 * ib32 + l];
        w0 = d_hip_apply_iq_signs4(iq3s_grid[i0], s8);
        w1 = d_hip_apply_iq_signs4(iq3s_grid[i1], s8 >> 4);
        int ls = 1 + 2 * ((blk->scales[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0F);
        scale = d_fp16_to_fp32(blk->d) * (float)ls;
    } else if (wtype == (uint32_t)GGMLType::IQ2_S) {
        const block_iq2_s* blk = reinterpret_cast<const block_iq2_s*>(row_ptr) + b;
        uint32_t qh = blk->qh[ib32];
        uint32_t idx = blk->qs[4 * ib32 + l] | ((qh << (8 - 2 * l)) & 0x300u);
        uint64_t g64 = iq2s_grid[idx];
        uint32_t s8 = blk->qs[32 + 4 * ib32 + l];
        w0 = d_hip_apply_iq_signs4((uint32_t)g64, s8);
        w1 = d_hip_apply_iq_signs4((uint32_t)(g64 >> 32), s8 >> 4);
        int ls = 2 * ((l < 2) ? (blk->scales[ib32] & 0x0F) : (blk->scales[ib32] >> 4)) + 1;
        scale = d_fp16_to_fp32(blk->d) * (0.125f * (float)ls);
    } else if (wtype == (uint32_t)GGMLType::IQ3_XXS) {
        const block_iq3_xxs* blk = reinterpret_cast<const block_iq3_xxs*>(row_ptr) + b;
        uint32_t aux32;
        memcpy(&aux32, blk->qs + 64 + 4 * ib32, 4);
        uint32_t s8 = d_unpack_ksigns_u8((uint8_t)((aux32 >> (7 * l)) & 127u));
        w0 = d_hip_apply_iq_signs4(iq3xxs_grid[blk->qs[8 * ib32 + 2 * l + 0]], s8);
        w1 = d_hip_apply_iq_signs4(iq3xxs_grid[blk->qs[8 * ib32 + 2 * l + 1]], s8 >> 4);
        int ls = 2 * (int)(aux32 >> 28) + 1;
        scale = d_fp16_to_fp32(blk->d) * (0.25f * (float)ls);
    } else if (wtype == (uint32_t)GGMLType::IQ2_XS) {
        const block_iq2_xs* blk = reinterpret_cast<const block_iq2_xs*>(row_ptr) + b;
        uint16_t q16 = blk->qs[4 * ib32 + l];
        uint64_t g64 = iq2xs_grid[q16 & 511u];
        uint32_t s8 = d_unpack_ksigns_u8((uint8_t)(q16 >> 9));
        w0 = d_hip_apply_iq_signs4((uint32_t)g64, s8);
        w1 = d_hip_apply_iq_signs4((uint32_t)(g64 >> 32), s8 >> 4);
        int ls = 2 * ((l < 2) ? (blk->scales[ib32] & 0x0F) : (blk->scales[ib32] >> 4)) + 1;
        scale = d_fp16_to_fp32(blk->d) * (0.125f * (float)ls);
    } else if (wtype == (uint32_t)GGMLType::IQ2_XXS) {
        const block_iq2_xxs* blk = reinterpret_cast<const block_iq2_xxs*>(row_ptr) + b;
        uint32_t aux0, aux1;
        memcpy(&aux0, blk->qs + 4 * ib32 + 0, 4);
        memcpy(&aux1, blk->qs + 4 * ib32 + 2, 4);
        uint32_t qbyte = (aux0 >> (8 * l)) & 0xFFu;
        uint64_t g64 = iq2xxs_grid[qbyte];
        uint32_t s8 = d_unpack_ksigns_u8((uint8_t)((aux1 >> (7 * l)) & 127u));
        w0 = d_hip_apply_iq_signs4((uint32_t)g64, s8);
        w1 = d_hip_apply_iq_signs4((uint32_t)(g64 >> 32), s8 >> 4);
        int ls = 2 * (int)(aux1 >> 28) + 1;
        scale = d_fp16_to_fp32(blk->d) * (0.125f * (float)ls);
    } else if (wtype == (uint32_t)GGMLType::IQ1_M) {
        const block_iq1_m* blk = reinterpret_cast<const block_iq1_m*>(row_ptr) + b;
        uint16_t sc[4];
        memcpy(sc, blk->scales, 8);
        uint16_t scale_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                             ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
        int tmp = sc[ib32 >> 1] >> (6 * (ib32 & 1));
        int ls = 2 * (((l < 2) ? tmp : (tmp >> 3)) & 7) + 1;
        uint32_t qhl = blk->qh[2 * ib32 + (l >> 1)] >> (4 * (l & 1));
        uint32_t g32 = iq1s_grid_gpu[blk->qs[4 * ib32 + l] | ((qhl & 7u) << 8)];
        w0 = (int32_t)(g32 & 0x0F0F0F0Fu);
        w1 = (int32_t)((g32 >> 4) & 0x0F0F0F0Fu);
        scale = d_fp16_to_fp32(scale_u16) * (float)ls;
        delta = ((qhl & 8u) ? -IQ1M_DELTA : IQ1M_DELTA) - 1.0f;
    } else if (wtype == (uint32_t)GGMLType::IQ1_S) {
        const block_iq1_s* blk = reinterpret_cast<const block_iq1_s*>(row_ptr) + b;
        uint16_t qh = blk->qh[ib32];
        int ls = 2 * ((qh >> 12) & 7) + 1;
        uint32_t g32 = iq1s_grid_gpu[blk->qs[4 * ib32 + l] | (((qh >> (3 * l)) & 7u) << 8)];
        w0 = (int32_t)(g32 & 0x0F0F0F0Fu);
        w1 = (int32_t)((g32 >> 4) & 0x0F0F0F0Fu);
        scale = d_fp16_to_fp32(blk->d) * (float)ls;
        delta = ((qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
    } else {
        w0 = 0; w1 = 0; scale = 0.0f;
    }
}

// ============================================================================
// Wave32 Quantized Row Dot Helpers (supports B = 1..8 reusing weight loads!)
// ============================================================================

template <int MAX_B>
__device__ __forceinline__ void dot_row_q8_0(
    const block_q8_0* __restrict__ wrow,
    const float* __restrict__ x,
    int K, int B, int lane,
    float acc[MAX_B]) {
    // 8 lanes per block_q8_0 (4 elements/lane) -> 4 blocks (128 elements) per wave step
    const int nb = K / 32;
    const int blk_in_step = lane >> 3;   // 0..3
    const int sub         = lane & 7;    // 0..7 (each handles 4 weights)
    const int e0          = sub * 4;

    for (int b = blk_in_step; b < nb; b += 4) {
        const block_q8_0* blk = wrow + b;
        float d = d_fp16_to_fp32(blk->d);
        uint32_t q4;
        memcpy(&q4, blk->qs + e0, 4);
        float w0 = d * (float)(int8_t)(q4 & 0xFF);
        float w1 = d * (float)(int8_t)((q4 >> 8) & 0xFF);
        float w2 = d * (float)(int8_t)((q4 >> 16) & 0xFF);
        float w3 = d * (float)(int8_t)((q4 >> 24) & 0xFF);
        int col = b * 32 + e0;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * K + col);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
            }
        }
    }
}

template <int MAX_B>
__device__ __forceinline__ void dot_row_q4_k(
    const block_q4_K* __restrict__ wrow,
    const float* __restrict__ x,
    int K, int B, int lane,
    float acc[MAX_B]) {
    // 32 lanes per super-block (256 elements): g = lane/8 (0..3), i = lane%8 (0..7)
    // Each lane loads 4 contiguous bytes of qs (128B coalesced wave load!) -> 4 lo + 4 hi weights
    const int nb = K / 256;
    const int g = lane >> 3;
    const int i = lane & 7;
    const int qs_off = g * 32 + i * 4;
    const int col_lo = g * 64 + i * 4;
    const int col_hi = g * 64 + 32 + i * 4;

    for (int b = 0; b < nb; ++b) {
        const block_q4_K* blk = wrow + b;
        float d    = d_fp16_to_fp32(blk->d);
        float dmin = d_fp16_to_fp32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * g + 0, blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * g + 1, blk->scales, sc2, m2);
        float d1 = d * sc1, mn1 = dmin * m1;
        float d2 = d * sc2, mn2 = dmin * m2;

        uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + qs_off);
        float wl0 = fmaf(d1, (float)((q4 >>  0) & 0xF), -mn1);
        float wl1 = fmaf(d1, (float)((q4 >>  8) & 0xF), -mn1);
        float wl2 = fmaf(d1, (float)((q4 >> 16) & 0xF), -mn1);
        float wl3 = fmaf(d1, (float)((q4 >> 24) & 0xF), -mn1);
        float wh0 = fmaf(d2, (float)((q4 >>  4) & 0xF), -mn2);
        float wh1 = fmaf(d2, (float)((q4 >> 12) & 0xF), -mn2);
        float wh2 = fmaf(d2, (float)((q4 >> 20) & 0xF), -mn2);
        float wh3 = fmaf(d2, (float)((q4 >> 28) & 0xF), -mn2);

        int base = b * 256;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const float* xt = x + (size_t)t * K + base;
                float4 xl = *reinterpret_cast<const float4*>(xt + col_lo);
                float4 xh = *reinterpret_cast<const float4*>(xt + col_hi);
                acc[t] = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, fmaf(wl3, xl.w, acc[t]))));
                acc[t] = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc[t]))));
            }
        }
    }
}

template <int MAX_B>
__device__ __forceinline__ void dot_row_q5_k(
    const block_q5_K* __restrict__ wrow,
    const float* __restrict__ x,
    int K, int B, int lane,
    float acc[MAX_B]) {
    const int nb = K / 256;
    const int g = lane >> 3;
    const int i = lane & 7;
    const int qs_off = g * 32 + i * 4;
    const int qh_off = i * 4;
    const int col_lo = g * 64 + i * 4;
    const int col_hi = g * 64 + 32 + i * 4;
    const uint32_t u1 = 1u << (2 * g);
    const uint32_t u2 = 2u << (2 * g);

    for (int b = 0; b < nb; ++b) {
        const block_q5_K* blk = wrow + b;
        float d    = d_fp16_to_fp32(blk->d);
        float dmin = d_fp16_to_fp32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * g + 0, blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * g + 1, blk->scales, sc2, m2);
        float d1 = d * sc1, mn1 = dmin * m1;
        float d2 = d * sc2, mn2 = dmin * m2;

        uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + qs_off);
        uint32_t qh = *reinterpret_cast<const uint32_t*>(blk->qh + qh_off);

        float wl0 = fmaf(d1, (float)(((q4 >>  0) & 0xF) + ((((qh >>  0) & u1) != 0) ? 16 : 0)), -mn1);
        float wl1 = fmaf(d1, (float)(((q4 >>  8) & 0xF) + ((((qh >>  8) & u1) != 0) ? 16 : 0)), -mn1);
        float wl2 = fmaf(d1, (float)(((q4 >> 16) & 0xF) + ((((qh >> 16) & u1) != 0) ? 16 : 0)), -mn1);
        float wl3 = fmaf(d1, (float)(((q4 >> 24) & 0xF) + ((((qh >> 24) & u1) != 0) ? 16 : 0)), -mn1);
        float wh0 = fmaf(d2, (float)(((q4 >>  4) & 0xF) + ((((qh >>  0) & u2) != 0) ? 16 : 0)), -mn2);
        float wh1 = fmaf(d2, (float)(((q4 >> 12) & 0xF) + ((((qh >>  8) & u2) != 0) ? 16 : 0)), -mn2);
        float wh2 = fmaf(d2, (float)(((q4 >> 20) & 0xF) + ((((qh >> 16) & u2) != 0) ? 16 : 0)), -mn2);
        float wh3 = fmaf(d2, (float)(((q4 >> 28) & 0xF) + ((((qh >> 24) & u2) != 0) ? 16 : 0)), -mn2);

        int base = b * 256;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const float* xt = x + (size_t)t * K + base;
                float4 xl = *reinterpret_cast<const float4*>(xt + col_lo);
                float4 xh = *reinterpret_cast<const float4*>(xt + col_hi);
                acc[t] = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, fmaf(wl3, xl.w, acc[t]))));
                acc[t] = fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc[t]))));
            }
        }
    }
}

template <int MAX_B>
__device__ __forceinline__ void dot_row_q6_k(
    const block_q6_K* __restrict__ wrow,
    const float* __restrict__ x,
    int K, int B, int lane,
    float acc[MAX_B]) {
    // 32 lanes per super-block (256 elements):
    // n = lane / 16 (0..1, 128-elem half), l0 = (lane & 15) * 2 (0,2,4,...,30)
    // Each lane handles l = l0 and l = l0+1 -> 4 pairs (l+0, l+32, l+64, l+96) = 8 elements!
    const int nb = K / 256;
    const int n  = lane >> 4;
    const int l0 = (lane & 15) * 2;
    const int is = l0 >> 4; // 0 or 1

    for (int b = 0; b < nb; ++b) {
        const block_q6_K* blk = wrow + b;
        float d = d_fp16_to_fp32(blk->d);
        const uint8_t* ql = blk->ql + n * 64;
        const uint8_t* qh = blk->qh + n * 32;
        const int8_t*  sc = blk->scales + n * 8;

        float s0 = d * (float)sc[is + 0];
        float s2 = d * (float)sc[is + 2];
        float s4 = d * (float)sc[is + 4];
        float s6 = d * (float)sc[is + 6];

        uint16_t ql_a, ql_b, qh_v;
        memcpy(&ql_a, ql + l0, 2);
        memcpy(&ql_b, ql + l0 + 32, 2);
        memcpy(&qh_v, qh + l0, 2);

        uint8_t qla0 = ql_a & 0xFF, qla1 = ql_a >> 8;
        uint8_t qlb0 = ql_b & 0xFF, qlb1 = ql_b >> 8;
        uint8_t qh0  = qh_v & 0xFF, qh1  = qh_v >> 8;

        float w1_0 = s0 * (float)((int)((qla0 & 0xF) | (((qh0 >> 0) & 3) << 4)) - 32);
        float w1_1 = s0 * (float)((int)((qla1 & 0xF) | (((qh1 >> 0) & 3) << 4)) - 32);
        float w2_0 = s2 * (float)((int)((qlb0 & 0xF) | (((qh0 >> 2) & 3) << 4)) - 32);
        float w2_1 = s2 * (float)((int)((qlb1 & 0xF) | (((qh1 >> 2) & 3) << 4)) - 32);
        float w3_0 = s4 * (float)((int)((qla0 >>  4) | (((qh0 >> 4) & 3) << 4)) - 32);
        float w3_1 = s4 * (float)((int)((qla1 >>  4) | (((qh1 >> 4) & 3) << 4)) - 32);
        float w4_0 = s6 * (float)((int)((qlb0 >>  4) | (((qh0 >> 6) & 3) << 4)) - 32);
        float w4_1 = s6 * (float)((int)((qlb1 >>  4) | (((qh1 >> 6) & 3) << 4)) - 32);

        int base = b * 256 + n * 128 + l0;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const float* xt = x + (size_t)t * K + base;
                float2 x1 = *reinterpret_cast<const float2*>(xt +  0);
                float2 x2 = *reinterpret_cast<const float2*>(xt + 32);
                float2 x3 = *reinterpret_cast<const float2*>(xt + 64);
                float2 x4 = *reinterpret_cast<const float2*>(xt + 96);
                acc[t] = fmaf(w1_0, x1.x, fmaf(w1_1, x1.y, acc[t]));
                acc[t] = fmaf(w2_0, x2.x, fmaf(w2_1, x2.y, acc[t]));
                acc[t] = fmaf(w3_0, x3.x, fmaf(w3_1, x3.y, acc[t]));
                acc[t] = fmaf(w4_0, x4.x, fmaf(w4_1, x4.y, acc[t]));
            }
        }
    }
}

template <int MAX_B>
__device__ __forceinline__ void dot_row_bf16(
    const uint16_t* __restrict__ wrow,
    const float* __restrict__ x,
    int K, int B, int lane,
    float acc[MAX_B]) {
    for (int col = lane * 4; col < K; col += 128) {
        ushort4 wb = *reinterpret_cast<const ushort4*>(wrow + col);
        float w0 = d_bf16_to_fp32(wb.x);
        float w1 = d_bf16_to_fp32(wb.y);
        float w2 = d_bf16_to_fp32(wb.z);
        float w3 = d_bf16_to_fp32(wb.w);
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * K + col);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
            }
        }
    }
}

template <int MAX_B>
__device__ __forceinline__ void dot_row_f32(
    const float* __restrict__ wrow,
    const float* __restrict__ x,
    int K, int B, int lane,
    float acc[MAX_B]) {
    for (int col = lane * 4; col < K; col += 128) {
        float4 wv = *reinterpret_cast<const float4*>(wrow + col);
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * K + col);
                acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
            }
        }
    }
}

// ============================================================================
// Generic Linear GEMV Kernel (4 waves = 128 threads = 4 rows per block)
// ============================================================================

template <int WTYPE, int MAX_B>
__global__ void k_gemv(const void* __restrict__ W, const float* __restrict__ x,
                       float* __restrict__ y, int M, int K, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + warp;
    if (row >= M) return;

    float acc[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) acc[t] = 0.0f;

    if constexpr (WTYPE == (int)GGMLType::Q8_0) {
        const block_q8_0* wrow = reinterpret_cast<const block_q8_0*>(W) + (size_t)row * (K / 32);
        dot_row_q8_0<MAX_B>(wrow, x, K, B, lane, acc);
    } else if constexpr (WTYPE == (int)GGMLType::Q4_K) {
        const block_q4_K* wrow = reinterpret_cast<const block_q4_K*>(W) + (size_t)row * (K / 256);
        dot_row_q4_k<MAX_B>(wrow, x, K, B, lane, acc);
    } else if constexpr (WTYPE == (int)GGMLType::Q5_K) {
        const block_q5_K* wrow = reinterpret_cast<const block_q5_K*>(W) + (size_t)row * (K / 256);
        dot_row_q5_k<MAX_B>(wrow, x, K, B, lane, acc);
    } else if constexpr (WTYPE == (int)GGMLType::Q6_K) {
        const block_q6_K* wrow = reinterpret_cast<const block_q6_K*>(W) + (size_t)row * (K / 256);
        dot_row_q6_k<MAX_B>(wrow, x, K, B, lane, acc);
    } else if constexpr (WTYPE == (int)GGMLType::BF16) {
        const uint16_t* wrow = reinterpret_cast<const uint16_t*>(W) + (size_t)row * K;
        dot_row_bf16<MAX_B>(wrow, x, K, B, lane, acc);
    } else if constexpr (WTYPE == (int)GGMLType::F32) {
        const float* wrow = reinterpret_cast<const float*>(W) + (size_t)row * K;
        dot_row_f32<MAX_B>(wrow, x, K, B, lane, acc);
    }

    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float sum = warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * M + row] = sum;
        }
    }
}

// Dequant kernels for Prefill GEMM (W -> FP16 [M_chunk, K])
__global__ void k_dequant_q8_0_to_f16(const block_q8_0* __restrict__ src, __half* __restrict__ dst, size_t n_blocks) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk = tid >> 5;
    int    idx = (int)(tid & 31);
    if (blk >= n_blocks) return;
    float d = d_fp16_to_fp32(src[blk].d);
    dst[tid] = __float2half(d * (float)src[blk].qs[idx]);
}

__global__ void k_dequant_q4_k_to_f16(const block_q4_K* __restrict__ src, __half* __restrict__ dst, size_t n_blocks) {
    size_t blk = blockIdx.x;
    if (blk >= n_blocks) return;
    int lane = threadIdx.x; // 32 threads per block
    const block_q4_K* b = src + blk;
    float d = d_fp16_to_fp32(b->d), dmin = d_fp16_to_fp32(b->dmin);
    int g = lane >> 3, i = lane & 7;
    uint8_t sc1, m1, sc2, m2;
    d_get_scale_min_k4(2*g, b->scales, sc1, m1);
    d_get_scale_min_k4(2*g+1, b->scales, sc2, m2);
    float d1 = d*sc1, mn1 = dmin*m1, d2 = d*sc2, mn2 = dmin*m2;
    uint32_t q4 = *reinterpret_cast<const uint32_t*>(b->qs + g*32 + i*4);
    __half* out = dst + blk * 256;
    for (int k = 0; k < 4; ++k) {
        uint8_t qv = (q4 >> (k*8)) & 0xFF;
        out[g*64 + i*4 + k]      = __float2half(fmaf(d1, (float)(qv & 0xF), -mn1));
        out[g*64 + 32 + i*4 + k] = __float2half(fmaf(d2, (float)(qv >> 4),  -mn2));
    }
}

__global__ void k_dequant_q5_k_to_f16(const block_q5_K* __restrict__ src, __half* __restrict__ dst, size_t n_blocks) {
    size_t blk = blockIdx.x;
    if (blk >= n_blocks) return;
    int lane = threadIdx.x;
    const block_q5_K* b = src + blk;
    float d = d_fp16_to_fp32(b->d), dmin = d_fp16_to_fp32(b->dmin);
    int g = lane >> 3, i = lane & 7;
    uint8_t sc1, m1, sc2, m2;
    d_get_scale_min_k4(2*g, b->scales, sc1, m1);
    d_get_scale_min_k4(2*g+1, b->scales, sc2, m2);
    float d1 = d*sc1, mn1 = dmin*m1, d2 = d*sc2, mn2 = dmin*m2;
    uint32_t q4 = *reinterpret_cast<const uint32_t*>(b->qs + g*32 + i*4);
    uint32_t qh = *reinterpret_cast<const uint32_t*>(b->qh + i*4);
    uint32_t u1 = 1u << (2*g), u2 = 2u << (2*g);
    __half* out = dst + blk * 256;
    for (int k = 0; k < 4; ++k) {
        uint8_t qv = (q4 >> (k*8)) & 0xFF;
        uint8_t hb = (qh >> (k*8)) & 0xFF;
        out[g*64 + i*4 + k]      = __float2half(fmaf(d1, (float)((qv & 0xF) + ((hb & u1) ? 16 : 0)), -mn1));
        out[g*64 + 32 + i*4 + k] = __float2half(fmaf(d2, (float)((qv >>  4) + ((hb & u2) ? 16 : 0)), -mn2));
    }
}

__global__ void k_dequant_q4_k_rpk_to_f16(const block_q4_K_rpk* __restrict__ src, __half* __restrict__ dst, size_t n_blocks) {
    size_t blk = blockIdx.x;
    if (blk >= n_blocks) return;
    int lane = threadIdx.x;
    const block_q4_K_rpk* b = src + blk;
    int g = lane >> 3, i = lane & 7;
    uint2 dm_raw = *reinterpret_cast<const uint2*>(b->dm + 4 * g);
    __half2 h0, h1; memcpy(&h0, &dm_raw.x, 4); memcpy(&h1, &dm_raw.y, 4);
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    float d1 = f0.x, mn1 = f0.y, d2 = f1.x, mn2 = f1.y;
    uint32_t q4 = *reinterpret_cast<const uint32_t*>(b->qs + g*32 + i*4);
    __half* out = dst + blk * 256;
    for (int k = 0; k < 4; ++k) {
        uint8_t qv = (q4 >> (k*8)) & 0xFF;
        out[g*64 + i*4 + k]      = __float2half(fmaf(d1, (float)(qv & 0xF), -mn1));
        out[g*64 + 32 + i*4 + k] = __float2half(fmaf(d2, (float)(qv >> 4),  -mn2));
    }
}

__global__ void k_dequant_q5_k_rpk_to_f16(const block_q5_K_rpk* __restrict__ src, __half* __restrict__ dst, size_t n_blocks) {
    size_t blk = blockIdx.x;
    if (blk >= n_blocks) return;
    int lane = threadIdx.x;
    const block_q5_K_rpk* b = src + blk;
    int g = lane >> 3, i = lane & 7;
    uint2 dm_raw = *reinterpret_cast<const uint2*>(b->dm + 4 * g);
    __half2 h0, h1; memcpy(&h0, &dm_raw.x, 4); memcpy(&h1, &dm_raw.y, 4);
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    float d1 = f0.x, mn1 = f0.y, d2 = f1.x, mn2 = f1.y;
    uint32_t q4 = *reinterpret_cast<const uint32_t*>(b->qs + g*32 + i*4);
    uint32_t qh = *reinterpret_cast<const uint32_t*>(b->qh + i*4);
    uint32_t u1 = 1u << (2*g), u2 = 2u << (2*g);
    __half* out = dst + blk * 256;
    for (int k = 0; k < 4; ++k) {
        uint8_t qv = (q4 >> (k*8)) & 0xFF;
        uint8_t hb = (qh >> (k*8)) & 0xFF;
        out[g*64 + i*4 + k]      = __float2half(fmaf(d1, (float)((qv & 0xF) + ((hb & u1) ? 16 : 0)), -mn1));
        out[g*64 + 32 + i*4 + k] = __float2half(fmaf(d2, (float)((qv >>  4) + ((hb & u2) ? 16 : 0)), -mn2));
    }
}

__global__ void k_dequant_q6_k_to_f16(const block_q6_K* __restrict__ src, __half* __restrict__ dst, size_t n_blocks) {
    size_t blk = blockIdx.x;
    if (blk >= n_blocks) return;
    int lane = threadIdx.x;
    const block_q6_K* b = src + blk;
    float d = d_fp16_to_fp32(b->d);
    int n = lane >> 4, l0 = (lane & 15) * 2, is = l0 >> 4;
    const uint8_t* ql = b->ql + n*64;
    const uint8_t* qh = b->qh + n*32;
    const int8_t*  sc = b->scales + n*8;
    __half* out = dst + blk * 256 + n * 128 + l0;
    for (int k = 0; k < 2; ++k) {
        uint8_t qla = ql[l0 + k], qlb = ql[l0 + 32 + k], qhv = qh[l0 + k];
        out[k +  0] = __float2half(d * sc[is+0] * (float)((int)((qla & 0xF) | (((qhv >> 0)&3)<<4)) - 32));
        out[k + 32] = __float2half(d * sc[is+2] * (float)((int)((qlb & 0xF) | (((qhv >> 2)&3)<<4)) - 32));
        out[k + 64] = __float2half(d * sc[is+4] * (float)((int)((qla >>  4) | (((qhv >> 4)&3)<<4)) - 32));
        out[k + 96] = __float2half(d * sc[is+6] * (float)((int)((qlb >>  4) | (((qhv >> 6)&3)<<4)) - 32));
    }
}

__global__ void k_cast_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_cast_bf16_to_f16(const uint16_t* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(d_bf16_to_fp32(src[i]));
}

// Generic fast wave32 IQ -> FP16 dequantizer for Prefill GEMM (128 threads = 4 warps = 4 superblocks/WG, 128-bit stores!)
template <uint32_t WTYPE>
__global__ void k_dequant_iq_to_f16(const void* __restrict__ src, __half* __restrict__ dst, size_t n_blocks) {
    size_t blk = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    int lane = threadIdx.x & 31; // 0..31
    int ib32 = lane >> 2;
    int l    = lane & 3;
    __half* out = dst + blk * 256;

    if constexpr (WTYPE == (uint32_t)GGMLType::IQ4_XS) {
        const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(src) + blk;
        int ls = ((b->scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0F) |
                 (((b->scales_h >> (2 * ib32)) & 3) << 4);
        float dl = d_fp16_to_fp32(b->d) * (float)(ls - 32);
        uint32_t q4;
        memcpy(&q4, b->qs + ib32 * 16 + l * 4, 4);
        __half2 lo0 = __float22half2_rn(make_float2(dl * (float)d_kvalues_iq4nl[(q4 >>  0) & 0x0Fu],
                                                    dl * (float)d_kvalues_iq4nl[(q4 >>  8) & 0x0Fu]));
        __half2 lo1 = __float22half2_rn(make_float2(dl * (float)d_kvalues_iq4nl[(q4 >> 16) & 0x0Fu],
                                                    dl * (float)d_kvalues_iq4nl[(q4 >> 24) & 0x0Fu]));
        __half2 hi0 = __float22half2_rn(make_float2(dl * (float)d_kvalues_iq4nl[(q4 >>  4) & 0x0Fu],
                                                    dl * (float)d_kvalues_iq4nl[(q4 >> 12) & 0x0Fu]));
        __half2 hi1 = __float22half2_rn(make_float2(dl * (float)d_kvalues_iq4nl[(q4 >> 20) & 0x0Fu],
                                                    dl * (float)d_kvalues_iq4nl[(q4 >> 28) & 0x0Fu]));
        __half2* olo = reinterpret_cast<__half2*>(out + ib32 * 32 + l * 4);
        __half2* ohi = reinterpret_cast<__half2*>(out + ib32 * 32 + 16 + l * 4);
        olo[0] = lo0; olo[1] = lo1;
        ohi[0] = hi0; ohi[1] = hi1;
    } else {
        int32_t w0, w1;
        float sc, dlt;
        d_decode_iq_lane8(WTYPE, src, (int)blk, ib32, l, w0, w1, sc, dlt);
        __half2 h[4];
        h[0] = __float22half2_rn(make_float2(sc * ((float)(int8_t)((w0 >>  0) & 0xFF) + dlt),
                                             sc * ((float)(int8_t)((w0 >>  8) & 0xFF) + dlt)));
        h[1] = __float22half2_rn(make_float2(sc * ((float)(int8_t)((w0 >> 16) & 0xFF) + dlt),
                                             sc * ((float)(int8_t)((w0 >> 24) & 0xFF) + dlt)));
        h[2] = __float22half2_rn(make_float2(sc * ((float)(int8_t)((w1 >>  0) & 0xFF) + dlt),
                                             sc * ((float)(int8_t)((w1 >>  8) & 0xFF) + dlt)));
        h[3] = __float22half2_rn(make_float2(sc * ((float)(int8_t)((w1 >> 16) & 0xFF) + dlt),
                                             sc * ((float)(int8_t)((w1 >> 24) & 0xFF) + dlt)));
        uint4 pack;
        memcpy(&pack, h, 16);
        *reinterpret_cast<uint4*>(out + ib32 * 32 + l * 8) = pack;
    }
}

// Split-K GEMV for short-M, large-K matrices (e.g., M=256..512, K=2048..8192):
// 1 block = 4 warps = 1 single output row, splitting K across all 4 warps -> 4x GPU occupancy!
template <int WTYPE, int MAX_B>
__global__ void k_gemv_splitk(const void* __restrict__ W, const float* __restrict__ x,
                              float* __restrict__ y, int M, int K, int B) {
    int row  = blockIdx.x;
    if (row >= M) return;
    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31; // 0..31

    float acc[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) acc[t] = 0.0f;

    if constexpr (WTYPE == (int)GGMLType::Q8_0) {
        const block_q8_0* wrow = reinterpret_cast<const block_q8_0*>(W) + (size_t)row * (K / 32);
        const int nb = K / 32;
        const int blk_in_step = lane >> 3; // 0..3
        const int e0 = (lane & 7) * 4;
        // 4 warps stride by 16 blocks (each warp does 4 blocks per step)
        for (int b = warp * 4 + blk_in_step; b < nb; b += 16) {
            const block_q8_0* blk = wrow + b;
            float d = d_fp16_to_fp32(blk->d);
            uint32_t q4;
            memcpy(&q4, blk->qs + e0, 4);
            float w0 = d * (float)(int8_t)(q4 & 0xFF);
            float w1 = d * (float)(int8_t)((q4 >> 8) & 0xFF);
            float w2 = d * (float)(int8_t)((q4 >> 16) & 0xFF);
            float w3 = d * (float)(int8_t)((q4 >> 24) & 0xFF);
            int col = b * 32 + e0;
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * K + col);
                    acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                }
            }
        }
    } else if constexpr (WTYPE == (int)GGMLType::F32) {
        const float* wrow = reinterpret_cast<const float*>(W) + (size_t)row * K;
        for (int col = (warp * 32 + lane) * 4; col < K; col += 512) {
            float4 wv = *reinterpret_cast<const float4*>(wrow + col);
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * K + col);
                    acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                }
            }
        }
    } else if constexpr (WTYPE == (int)GGMLType::BF16) {
        const uint16_t* wrow = reinterpret_cast<const uint16_t*>(W) + (size_t)row * K;
        for (int col = (warp * 32 + lane) * 4; col < K; col += 512) {
            ushort4 wb = *reinterpret_cast<const ushort4*>(wrow + col);
            float w0 = d_bf16_to_fp32(wb.x), w1 = d_bf16_to_fp32(wb.y),
                  w2 = d_bf16_to_fp32(wb.z), w3 = d_bf16_to_fp32(wb.w);
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * K + col);
                    acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                }
            }
        }
    }

    __shared__ float smem[4][MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float ws = warp_sum(acc[t]);
            if (lane == 0) smem[warp][t] = ws;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < B) {
        y[(size_t)lane * M + row] = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

struct block_q8_1 {
    float  d;
    float  s;
    int8_t qs[32];
};

static block_q8_1* g_q8_1_buf = nullptr;
static size_t      g_q8_1_cap = 0;
static block_q8_1* g_moe_hq_buf = nullptr;
static size_t      g_moe_hq_cap = 0;

static inline block_q8_1* ensure_q8_1_buf(size_t n_blocks) {
    if (n_blocks > g_q8_1_cap) {
        if (g_q8_1_buf) (void)hipFree(g_q8_1_buf);
        g_q8_1_cap = std::max<size_t>(n_blocks, 4096); // 160 KB covers up to B=8, K=16384!
        HIP_CHECK(hipMalloc(&g_q8_1_buf, g_q8_1_cap * sizeof(block_q8_1)));
    }
    return g_q8_1_buf;
}

static inline block_q8_1* ensure_moe_hq_buf(size_t n_blocks) {
    if (n_blocks > g_moe_hq_cap) {
        if (g_moe_hq_buf) (void)hipFree(g_moe_hq_buf);
        g_moe_hq_cap = std::max<size_t>(n_blocks, 8192); // 320 KB covers up to max_u=64, B=8, n_ff=512!
        HIP_CHECK(hipMalloc(&g_moe_hq_buf, g_moe_hq_cap * sizeof(block_q8_1)));
    }
    return g_moe_hq_buf;
}

__global__ void k_quant_q8_1(const float* __restrict__ x, block_q8_1* __restrict__ y, int n_blocks) {
    int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    int lane = threadIdx.x & 31;
    float v = x[(size_t)blk * 32 + lane];
    float amax = warp_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * id)));
    y[blk].qs[lane] = (int8_t)q;
    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor(sum_q, off, 32);
    if (lane == 0) {
        y[blk].d = d;
        y[blk].s = d * (float)sum_q;
    }
}

// Quantize only active (u, t) rows of MoE intermediate h_scratch [max_u * B, n_ff] into block_q8_1!
__global__ void k_quant_moe_h_q8_1(
    const float* __restrict__ h_scratch,
    const GpuMoeList* __restrict__ gpu_list,
    block_q8_1* __restrict__ h_q8,
    int n_ff, int B) {
    int u = blockIdx.x;
    int t = blockIdx.y;
    if (u >= gpu_list->n_unique) return;
    if (!((gpu_list->tok_mask[u] >> t) & 1u)) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb32 = n_ff >> 5; // 16 for n_ff=512
    const float* src = h_scratch + (size_t)(u * B + t) * n_ff;
    block_q8_1*  dst = h_q8      + (size_t)(u * B + t) * nb32;
    for (int blk = warp; blk < nb32; blk += 4) {
        float v = src[blk * 32 + lane];
        float amax = warp_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        dst[blk].qs[lane] = (int8_t)q;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor(sum_q, off, 32);
        if (lane == 0) {
            dst[blk].d = d;
            dst[blk].s = d * (float)sum_q;
        }
    }
}

__device__ __forceinline__ int32_t d_udot4(int32_t u_a, int32_t s_b, int32_t acc) {
    return __builtin_amdgcn_sudot4(false, u_a, true, s_b, acc, false);
}

// Cooperative 128-thread LDS staging of X [B, nb32] block_q8_1 (40 B/block, 4-byte aligned)
__device__ __forceinline__ void d_stage_x_lds(const block_q8_1* __restrict__ X, block_q8_1* sX, int B, int nb32) {
    const int total_u32 = (B * nb32 * (int)sizeof(block_q8_1)) >> 2;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(X);
    uint32_t*       dst = reinterpret_cast<uint32_t*>(sX);
    for (int idx = threadIdx.x; idx < total_u32; idx += 128) dst[idx] = src[idx];
    __syncthreads();
}

// Fast RDNA4 128-bit + LDS X + R-row ILP Q8_0 x Q8_1 GEMV (2 lanes/block = 16 blocks/step, 4 sdot4/fmaf)
template <int MAX_B, int R>
__global__ void k_gemv_q8_sudot4(const block_q8_0* __restrict__ W, const block_q8_1* __restrict__ X,
                                 float* __restrict__ Y, int M, int K, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 4 + warp) * R;
    const int nb = K >> 5;
    const int blk_lane = lane >> 1; // 0..15
    const int h16      = lane & 1;  // 0 or 1

    extern __shared__ uint8_t smem_raw[];
    block_q8_1* sX = reinterpret_cast<block_q8_1*>(smem_raw);
    d_stage_x_lds(X, sX, B, nb);
    if (row_base >= M) return;

    float acc[R][MAX_B];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    for (int b = blk_lane; b < nb; b += 16) {
        uint4 xv[MAX_B];
        float xd[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xb = sX + t * nb + b;
                memcpy(&xv[t], xb->qs + h16 * 16, 16);
                xd[t] = xb->d;
            }
        }
        uint4 wv[R];
        float wd[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                const block_q8_0* wb = W + (size_t)row * nb + b;
                wd[r] = d_fp16_to_fp32(wb->d);
                memcpy(&wv[r], wb->qs + h16 * 16, 16);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if (t < B) {
                        int32_t dp = d_sdot4((int32_t)wv[r].x, (int32_t)xv[t].x, 0);
                        dp = d_sdot4((int32_t)wv[r].y, (int32_t)xv[t].y, dp);
                        dp = d_sdot4((int32_t)wv[r].z, (int32_t)xv[t].z, dp);
                        dp = d_sdot4((int32_t)wv[r].w, (int32_t)xv[t].w, dp);
                        acc[r][t] = fmaf(wd[r] * xd[t], (float)dp, acc[r][t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < M) {
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float s = warp_sum(acc[r][t]);
                    if (lane == 0) Y[(size_t)t * M + row] = s;
                }
            }
        }
    }
}

// Split-K 128-bit RDNA4 sudot4 Q8_0 x Q8_1 GEMV for short-M (<= 512), large-K (>= 1024)
template <int MAX_B, bool FUSE_HC_SPLIT>
__global__ void k_gemv_q8_sudot4_splitk(
    const block_q8_0* __restrict__ W, const block_q8_1* __restrict__ X,
    float* __restrict__ Y, float* __restrict__ Y_inj,
    int M, int K, int B, int hc_lr, int hc) {
    int row  = blockIdx.x;
    if (row >= M) return;
    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31;

    const int nb = K >> 5;
    const block_q8_0* wrow = W + (size_t)row * nb;
    const int blk_in_step = lane >> 1; // 0..15
    const int h16 = lane & 1;          // 0 or 1

    float acc[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) acc[t] = 0.0f;

    for (int b = warp * 16 + blk_in_step; b < nb; b += 64) {
        const block_q8_0* wb = wrow + b;
        float wd = d_fp16_to_fp32(wb->d);
        uint4 wv;
        memcpy(&wv, wb->qs + h16 * 16, 16);
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xb = X + (size_t)t * nb + b;
                uint4 xv;
                memcpy(&xv, xb->qs + h16 * 16, 16);
                int32_t dp = d_sdot4((int32_t)wv.x, (int32_t)xv.x, 0);
                dp = d_sdot4((int32_t)wv.y, (int32_t)xv.y, dp);
                dp = d_sdot4((int32_t)wv.z, (int32_t)xv.z, dp);
                dp = d_sdot4((int32_t)wv.w, (int32_t)xv.w, dp);
                acc[t] = fmaf(wd * xb->d, (float)dp, acc[t]);
            }
        }
    }

    __shared__ float smem[4][MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float ws = warp_sum(acc[t]);
            if (lane == 0) smem[warp][t] = ws;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < B) {
        float val = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
        if constexpr (FUSE_HC_SPLIT) {
            val *= (1.0f / (float)hc);
            if (row < hc_lr) Y[(size_t)lane * hc_lr + row] = d_silu(val);
            else             Y_inj[(size_t)lane * hc + (row - hc_lr)] = val;
        } else {
            Y[(size_t)lane * M + row] = val;
        }
    }
}

// Fast RDNA4 128-bit + LDS X + R-row ILP IQ4_XS x Q8_1 GEMV (8 lanes/super-block, 8 sdot4/fmaf)
template <int MAX_B, int R>
__global__ void k_gemv_iq4_xs_sdot4(const block_iq4_xs* __restrict__ W, const block_q8_1* __restrict__ X,
                                    float* __restrict__ Y, int M, int K, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 4 + warp) * R;
    const int nb   = K >> 8;
    const int nb32 = K >> 5;
    const int blk_lane = lane >> 3; // 0..3 (4 super-blocks/step)
    const int ib32     = lane & 7;  // 0..7 (32 elements/lane)

    extern __shared__ uint8_t smem_raw[];
    block_q8_1* sX = reinterpret_cast<block_q8_1*>(smem_raw);
    d_stage_x_lds(X, sX, B, nb32);
    if (row_base >= M) return;

    float acc[R][MAX_B];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    auto map4 = [](uint32_t q4, int32_t& wl, int32_t& wh) {
        wl = (int32_t)(((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >>  0) & 0xF])       |
                       ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >>  8) & 0xF] <<  8) |
                       ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 16) & 0xF] << 16) |
                       ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 24) & 0xF] << 24));
        wh = (int32_t)(((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >>  4) & 0xF])       |
                       ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 12) & 0xF] <<  8) |
                       ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 20) & 0xF] << 16) |
                       ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 28) & 0xF] << 24));
    };

    for (int b = blk_lane; b < nb; b += 4) {
        int blk32 = b * 8 + ib32;
        uint4 xl[MAX_B], xh[MAX_B];
        float xd[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xb = sX + t * nb32 + blk32;
                memcpy(&xl[t], xb->qs +  0, 16);
                memcpy(&xh[t], xb->qs + 16, 16);
                xd[t] = xb->d;
            }
        }
        uint4 qv[R];
        float wd[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                const block_iq4_xs* blk = W + (size_t)row * nb + b;
                int ls = ((blk->scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0F) |
                         (((blk->scales_h >> (2 * ib32)) & 3) << 4);
                wd[r] = d_fp16_to_fp32(blk->d) * (float)(ls - 32);
                memcpy(&qv[r], blk->qs + ib32 * 16, 16);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                int32_t wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3;
                map4(qv[r].x, wl0, wh0); map4(qv[r].y, wl1, wh1);
                map4(qv[r].z, wl2, wh2); map4(qv[r].w, wl3, wh3);
                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if (t < B) {
                        int32_t dp = d_sdot4(wl0, (int32_t)xl[t].x, 0);
                        dp = d_sdot4(wh0, (int32_t)xh[t].x, dp);
                        dp = d_sdot4(wl1, (int32_t)xl[t].y, dp);
                        dp = d_sdot4(wh1, (int32_t)xh[t].y, dp);
                        dp = d_sdot4(wl2, (int32_t)xl[t].z, dp);
                        dp = d_sdot4(wh2, (int32_t)xh[t].z, dp);
                        dp = d_sdot4(wl3, (int32_t)xl[t].w, dp);
                        dp = d_sdot4(wh3, (int32_t)xh[t].w, dp);
                        acc[r][t] = fmaf(wd[r] * xd[t], (float)dp, acc[r][t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < M) {
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float s = warp_sum(acc[r][t]);
                    if (lane == 0) Y[(size_t)t * M + row] = s;
                }
            }
        }
    }
}

// Fast RDNA4 128-bit + LDS X + R-row ILP Q4_K / Q5_K / Q6_K x Q8_1 GEMV kernels (8 lanes/super-block!)
template <int MAX_B, int R>
__global__ void k_gemv_q4k_sudot4(const block_q4_K* __restrict__ W, const block_q8_1* __restrict__ X,
                                  float* __restrict__ Y, int M, int K, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 4 + warp) * R;
    const int nb   = K >> 8;
    const int nb32 = K >> 5;
    const int blk_lane = lane >> 3; // 0..3 (4 super-blocks/step)
    const int sub      = lane & 7;  // 0..7
    const int g        = sub >> 1;  // 0..3
    const int h16      = sub & 1;   // 0 or 1
    const int sh       = (g & 1) * 16;

    extern __shared__ uint8_t smem_raw[];
    block_q8_1* sX = reinterpret_cast<block_q8_1*>(smem_raw);
    d_stage_x_lds(X, sX, B, nb32);
    if (row_base >= M) return;

    float acc[R][MAX_B];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    for (int b = blk_lane; b < nb; b += 4) {
        int b_lo = b * 8 + 2 * g;
        int b_hi = b_lo + 1;
        uint4 xl[MAX_B], xh[MAX_B];
        float xdl[MAX_B], xdh[MAX_B], xsl[MAX_B], xsh[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xlo = sX + t * nb32 + b_lo;
                const block_q8_1* xhi = sX + t * nb32 + b_hi;
                memcpy(&xl[t], xlo->qs + h16 * 16, 16);
                memcpy(&xh[t], xhi->qs + h16 * 16, 16);
                xdl[t] = xlo->d; xdh[t] = xhi->d;
                xsl[t] = xlo->s; xsh[t] = xhi->s;
            }
        }
        uint4 hdr[R], qv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                const block_q4_K* blk = W + (size_t)row * nb + b;
                hdr[r] = *reinterpret_cast<const uint4*>(blk);
                qv[r]  = *reinterpret_cast<const uint4*>(blk->qs + g * 32 + h16 * 16);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                __half2 dh2; memcpy(&dh2, &hdr[r].x, 4);
                float2 df2 = __half22float2(dh2);
                float d = df2.x, dmin = df2.y;
                uint32_t s0 = hdr[r].y, s1 = hdr[r].z, s2 = hdr[r].w;
                uint32_t d12, m12;
                if (g < 2) {
                    d12 = (s0 >> sh) & 0x00003F3Fu;
                    m12 = (s1 >> sh) & 0x00003F3Fu;
                } else {
                    d12 = ((s2 >> sh) & 0x00000F0Fu) | (((s0 >> (sh + 2)) & 0x00003030u));
                    m12 = ((s2 >> (sh + 4)) & 0x00000F0Fu) | (((s1 >> (sh + 2)) & 0x00003030u));
                }
                float d1 = d * (float)(d12 & 0xFFu), d2 = d * (float)((d12 >> 8) & 0xFFu);
                float mn1 = dmin * (float)(m12 & 0xFFu), mn2 = dmin * (float)((m12 >> 8) & 0xFFu);
                int32_t wl0 = (int32_t)(qv[r].x & 0x0F0F0F0Fu), wh0 = (int32_t)((qv[r].x >> 4) & 0x0F0F0F0Fu);
                int32_t wl1 = (int32_t)(qv[r].y & 0x0F0F0F0Fu), wh1 = (int32_t)((qv[r].y >> 4) & 0x0F0F0F0Fu);
                int32_t wl2 = (int32_t)(qv[r].z & 0x0F0F0F0Fu), wh2 = (int32_t)((qv[r].z >> 4) & 0x0F0F0F0Fu);
                int32_t wl3 = (int32_t)(qv[r].w & 0x0F0F0F0Fu), wh3 = (int32_t)((qv[r].w >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if (t < B) {
                        int32_t dpl = d_udot4(wl0, (int32_t)xl[t].x, 0);
                        dpl = d_udot4(wl1, (int32_t)xl[t].y, dpl);
                        dpl = d_udot4(wl2, (int32_t)xl[t].z, dpl);
                        dpl = d_udot4(wl3, (int32_t)xl[t].w, dpl);
                        int32_t dph = d_udot4(wh0, (int32_t)xh[t].x, 0);
                        dph = d_udot4(wh1, (int32_t)xh[t].y, dph);
                        dph = d_udot4(wh2, (int32_t)xh[t].z, dph);
                        dph = d_udot4(wh3, (int32_t)xh[t].w, dph);
                        acc[r][t] = fmaf(d1 * xdl[t], (float)dpl, fmaf(d2 * xdh[t], (float)dph, acc[r][t]));
                        if (h16 == 0) acc[r][t] -= fmaf(mn1, xsl[t], mn2 * xsh[t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < M) {
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float s = warp_sum(acc[r][t]);
                    if (lane == 0) Y[(size_t)t * M + row] = s;
                }
            }
        }
    }
}

template <int MAX_B, int R>
__global__ void k_gemv_q5k_sudot4(const block_q5_K* __restrict__ W, const block_q8_1* __restrict__ X,
                                  float* __restrict__ Y, int M, int K, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 4 + warp) * R;
    const int nb   = K >> 8;
    const int nb32 = K >> 5;
    const int blk_lane = lane >> 3;
    const int sub      = lane & 7;
    const int g        = sub >> 1;
    const int h16      = sub & 1;
    const int sh       = (g & 1) * 16;

    extern __shared__ uint8_t smem_raw[];
    block_q8_1* sX = reinterpret_cast<block_q8_1*>(smem_raw);
    d_stage_x_lds(X, sX, B, nb32);
    if (row_base >= M) return;

    float acc[R][MAX_B];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    for (int b = blk_lane; b < nb; b += 4) {
        int b_lo = b * 8 + 2 * g;
        int b_hi = b_lo + 1;
        uint4 xl[MAX_B], xh[MAX_B];
        float xdl[MAX_B], xdh[MAX_B], xsl[MAX_B], xsh[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xlo = sX + t * nb32 + b_lo;
                const block_q8_1* xhi = sX + t * nb32 + b_hi;
                memcpy(&xl[t], xlo->qs + h16 * 16, 16);
                memcpy(&xh[t], xhi->qs + h16 * 16, 16);
                xdl[t] = xlo->d; xdh[t] = xhi->d;
                xsl[t] = xlo->s; xsh[t] = xhi->s;
            }
        }
        uint4 hdr[R], qv[R], qhv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                const block_q5_K* blk = W + (size_t)row * nb + b;
                hdr[r] = *reinterpret_cast<const uint4*>(blk);
                qhv[r] = *reinterpret_cast<const uint4*>(blk->qh + h16 * 16);
                qv[r]  = *reinterpret_cast<const uint4*>(blk->qs + g * 32 + h16 * 16);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                __half2 dh2; memcpy(&dh2, &hdr[r].x, 4);
                float2 df2 = __half22float2(dh2);
                float d = df2.x, dmin = df2.y;
                uint32_t s0 = hdr[r].y, s1 = hdr[r].z, s2 = hdr[r].w;
                uint32_t d12, m12;
                if (g < 2) {
                    d12 = (s0 >> sh) & 0x00003F3Fu;
                    m12 = (s1 >> sh) & 0x00003F3Fu;
                } else {
                    d12 = ((s2 >> sh) & 0x00000F0Fu) | (((s0 >> (sh + 2)) & 0x00003030u));
                    m12 = ((s2 >> (sh + 4)) & 0x00000F0Fu) | (((s1 >> (sh + 2)) & 0x00003030u));
                }
                float d1 = d * (float)(d12 & 0xFFu), d2 = d * (float)((d12 >> 8) & 0xFFu);
                float mn1 = dmin * (float)(m12 & 0xFFu), mn2 = dmin * (float)((m12 >> 8) & 0xFFu);
                int shl = 2 * g, shh = 2 * g + 1;
                int32_t wl0 = (int32_t)((qv[r].x & 0x0F0F0F0Fu) | (((qhv[r].x >> shl) & 0x01010101u) << 4));
                int32_t wh0 = (int32_t)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qhv[r].x >> shh) & 0x01010101u) << 4));
                int32_t wl1 = (int32_t)((qv[r].y & 0x0F0F0F0Fu) | (((qhv[r].y >> shl) & 0x01010101u) << 4));
                int32_t wh1 = (int32_t)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qhv[r].y >> shh) & 0x01010101u) << 4));
                int32_t wl2 = (int32_t)((qv[r].z & 0x0F0F0F0Fu) | (((qhv[r].z >> shl) & 0x01010101u) << 4));
                int32_t wh2 = (int32_t)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qhv[r].z >> shh) & 0x01010101u) << 4));
                int32_t wl3 = (int32_t)((qv[r].w & 0x0F0F0F0Fu) | (((qhv[r].w >> shl) & 0x01010101u) << 4));
                int32_t wh3 = (int32_t)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qhv[r].w >> shh) & 0x01010101u) << 4));
                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if (t < B) {
                        int32_t dpl = d_udot4(wl0, (int32_t)xl[t].x, 0);
                        dpl = d_udot4(wl1, (int32_t)xl[t].y, dpl);
                        dpl = d_udot4(wl2, (int32_t)xl[t].z, dpl);
                        dpl = d_udot4(wl3, (int32_t)xl[t].w, dpl);
                        int32_t dph = d_udot4(wh0, (int32_t)xh[t].x, 0);
                        dph = d_udot4(wh1, (int32_t)xh[t].y, dph);
                        dph = d_udot4(wh2, (int32_t)xh[t].z, dph);
                        dph = d_udot4(wh3, (int32_t)xh[t].w, dph);
                        acc[r][t] = fmaf(d1 * xdl[t], (float)dpl, fmaf(d2 * xdh[t], (float)dph, acc[r][t]));
                        if (h16 == 0) acc[r][t] -= fmaf(mn1, xsl[t], mn2 * xsh[t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < M) {
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float s = warp_sum(acc[r][t]);
                    if (lane == 0) Y[(size_t)t * M + row] = s;
                }
            }
        }
    }
}

template <int MAX_B, int R>
__global__ void k_gemv_q6k_sudot4(const block_q6_K* __restrict__ W, const block_q8_1* __restrict__ X,
                                  float* __restrict__ Y, int M, int K, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 4 + warp) * R;
    const int nb   = K >> 8;
    const int nb32 = K >> 5;
    const int blk_lane = lane >> 3; // 0..3 (4 super-blocks/step)
    const int sub      = lane & 7;  // 0..7
    const int n        = sub >> 2;  // 0..1
    const int q32      = (sub >> 1) & 1;
    const int is       = sub & 1;   // 16-elem half of 32-elem sub-block

    extern __shared__ uint8_t smem_raw[];
    block_q8_1* sX = reinterpret_cast<block_q8_1*>(smem_raw);
    d_stage_x_lds(X, sX, B, nb32);
    if (row_base >= M) return;

    float acc[R][MAX_B];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    auto unpack6 = [&](uint32_t ql, uint32_t qh, int32_t& wa, int32_t& wb) {
        uint32_t ua = (ql & 0x0F0F0F0Fu) | (((qh >> (q32 * 2)) & 0x03030303u) << 4);
        uint32_t ub = ((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> (q32 * 2 + 4)) & 0x03030303u) << 4);
        wa = (int32_t)((ua & 0x1F1F1F1Fu) | (((~ua) & 0x20202020u) * 7u));
        wb = (int32_t)((ub & 0x1F1F1F1Fu) | (((~ub) & 0x20202020u) * 7u));
    };

    for (int b = blk_lane; b < nb; b += 4) {
        int blk_a = b * 8 + n * 4 + q32;
        int blk_b = blk_a + 2;
        uint4 xva[MAX_B], xvb[MAX_B];
        float xda[MAX_B], xdb[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xa = sX + t * nb32 + blk_a;
                const block_q8_1* xb = sX + t * nb32 + blk_b;
                memcpy(&xva[t], xa->qs + is * 16, 16);
                memcpy(&xvb[t], xb->qs + is * 16, 16);
                xda[t] = xa->d; xdb[t] = xb->d;
            }
        }
        uint4 qlv[R], qhv[R];
        float sa[R], sb[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                const block_q6_K* blk = W + (size_t)row * nb + b;
                float d = d_fp16_to_fp32(blk->d);
                memcpy(&qlv[r], blk->ql + n * 64 + q32 * 32 + is * 16, 16);
                memcpy(&qhv[r], blk->qh + n * 32 + is * 16, 16);
                const int8_t* sc = blk->scales + n * 8;
                sa[r] = d * (float)sc[is + q32 * 2];
                sb[r] = d * (float)sc[is + q32 * 2 + 4];
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                int32_t wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3;
                unpack6(qlv[r].x, qhv[r].x, wa0, wb0);
                unpack6(qlv[r].y, qhv[r].y, wa1, wb1);
                unpack6(qlv[r].z, qhv[r].z, wa2, wb2);
                unpack6(qlv[r].w, qhv[r].w, wa3, wb3);
                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if (t < B) {
                        int32_t dpa = d_sdot4(wa0, (int32_t)xva[t].x, 0);
                        dpa = d_sdot4(wa1, (int32_t)xva[t].y, dpa);
                        dpa = d_sdot4(wa2, (int32_t)xva[t].z, dpa);
                        dpa = d_sdot4(wa3, (int32_t)xva[t].w, dpa);
                        int32_t dpb = d_sdot4(wb0, (int32_t)xvb[t].x, 0);
                        dpb = d_sdot4(wb1, (int32_t)xvb[t].y, dpb);
                        dpb = d_sdot4(wb2, (int32_t)xvb[t].z, dpb);
                        dpb = d_sdot4(wb3, (int32_t)xvb[t].w, dpb);
                        acc[r][t] = fmaf(sa[r] * xda[t], (float)dpa, fmaf(sb[r] * xdb[t], (float)dpb, acc[r][t]));
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < M) {
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float s = warp_sum(acc[r][t]);
                    if (lane == 0) Y[(size_t)t * M + row] = s;
                }
            }
        }
    }
}

// Repacked Q4_K (160B, 16B-aligned, pre-expanded fp16 dm[8]): zero scale bit-unpack ALU!
template <int MAX_B, int R>
__global__ void k_gemv_q4k_rpk_sudot4(const block_q4_K_rpk* __restrict__ W, const block_q8_1* __restrict__ X,
                                      float* __restrict__ Y, int M, int K, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 4 + warp) * R;
    const int nb   = K >> 8;
    const int nb32 = K >> 5;
    const int blk_lane = lane >> 3; // 0..3
    const int sub      = lane & 7;  // 0..7
    const int g        = sub >> 1;  // 0..3
    const int h16      = sub & 1;   // 0 or 1

    extern __shared__ uint8_t smem_raw[];
    block_q8_1* sX = reinterpret_cast<block_q8_1*>(smem_raw);
    d_stage_x_lds(X, sX, B, nb32);
    if (row_base >= M) return;

    float acc[R][MAX_B];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    for (int b = blk_lane; b < nb; b += 4) {
        int b_lo = b * 8 + 2 * g;
        int b_hi = b_lo + 1;
        uint4 xl[MAX_B], xh[MAX_B];
        float xdl[MAX_B], xdh[MAX_B], xsl[MAX_B], xsh[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xlo = sX + t * nb32 + b_lo;
                const block_q8_1* xhi = sX + t * nb32 + b_hi;
                memcpy(&xl[t], xlo->qs + h16 * 16, 16);
                memcpy(&xh[t], xhi->qs + h16 * 16, 16);
                xdl[t] = xlo->d; xdh[t] = xhi->d;
                xsl[t] = xlo->s; xsh[t] = xhi->s;
            }
        }
        uint2 dm_raw[R];
        uint4 qv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                const block_q4_K_rpk* blk = W + (size_t)row * nb + b;
                dm_raw[r] = *reinterpret_cast<const uint2*>(blk->dm + 4 * g);
                qv[r]     = *reinterpret_cast<const uint4*>(blk->qs + g * 32 + h16 * 16);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                __half2 h0, h1;
                memcpy(&h0, &dm_raw[r].x, 4);
                memcpy(&h1, &dm_raw[r].y, 4);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                float d1 = f0.x, mn1 = f0.y, d2 = f1.x, mn2 = f1.y;
                int32_t wl0 = (int32_t)(qv[r].x & 0x0F0F0F0Fu), wh0 = (int32_t)((qv[r].x >> 4) & 0x0F0F0F0Fu);
                int32_t wl1 = (int32_t)(qv[r].y & 0x0F0F0F0Fu), wh1 = (int32_t)((qv[r].y >> 4) & 0x0F0F0F0Fu);
                int32_t wl2 = (int32_t)(qv[r].z & 0x0F0F0F0Fu), wh2 = (int32_t)((qv[r].z >> 4) & 0x0F0F0F0Fu);
                int32_t wl3 = (int32_t)(qv[r].w & 0x0F0F0F0Fu), wh3 = (int32_t)((qv[r].w >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if (t < B) {
                        int32_t dpl = d_udot4(wl0, (int32_t)xl[t].x, 0);
                        dpl = d_udot4(wl1, (int32_t)xl[t].y, dpl);
                        dpl = d_udot4(wl2, (int32_t)xl[t].z, dpl);
                        dpl = d_udot4(wl3, (int32_t)xl[t].w, dpl);
                        int32_t dph = d_udot4(wh0, (int32_t)xh[t].x, 0);
                        dph = d_udot4(wh1, (int32_t)xh[t].y, dph);
                        dph = d_udot4(wh2, (int32_t)xh[t].z, dph);
                        dph = d_udot4(wh3, (int32_t)xh[t].w, dph);
                        acc[r][t] = fmaf(d1 * xdl[t], (float)dpl, fmaf(d2 * xdh[t], (float)dph, acc[r][t]));
                        if (h16 == 0) acc[r][t] -= fmaf(mn1, xsl[t], mn2 * xsh[t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < M) {
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float s = warp_sum(acc[r][t]);
                    if (lane == 0) Y[(size_t)t * M + row] = s;
                }
            }
        }
    }
}

// Repacked Q5_K (192B, 16B-aligned, pre-expanded fp16 dm[8]): zero scale bit-unpack ALU!
template <int MAX_B, int R>
__global__ void k_gemv_q5k_rpk_sudot4(const block_q5_K_rpk* __restrict__ W, const block_q8_1* __restrict__ X,
                                      float* __restrict__ Y, int M, int K, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 4 + warp) * R;
    const int nb   = K >> 8;
    const int nb32 = K >> 5;
    const int blk_lane = lane >> 3;
    const int sub      = lane & 7;
    const int g        = sub >> 1;
    const int h16      = sub & 1;

    extern __shared__ uint8_t smem_raw[];
    block_q8_1* sX = reinterpret_cast<block_q8_1*>(smem_raw);
    d_stage_x_lds(X, sX, B, nb32);
    if (row_base >= M) return;

    float acc[R][MAX_B];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    for (int b = blk_lane; b < nb; b += 4) {
        int b_lo = b * 8 + 2 * g;
        int b_hi = b_lo + 1;
        uint4 xl[MAX_B], xh[MAX_B];
        float xdl[MAX_B], xdh[MAX_B], xsl[MAX_B], xsh[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xlo = sX + t * nb32 + b_lo;
                const block_q8_1* xhi = sX + t * nb32 + b_hi;
                memcpy(&xl[t], xlo->qs + h16 * 16, 16);
                memcpy(&xh[t], xhi->qs + h16 * 16, 16);
                xdl[t] = xlo->d; xdh[t] = xhi->d;
                xsl[t] = xlo->s; xsh[t] = xhi->s;
            }
        }
        uint2 dm_raw[R];
        uint4 qhv[R], qv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                const block_q5_K_rpk* blk = W + (size_t)row * nb + b;
                dm_raw[r] = *reinterpret_cast<const uint2*>(blk->dm + 4 * g);
                qhv[r]    = *reinterpret_cast<const uint4*>(blk->qh + h16 * 16);
                qv[r]     = *reinterpret_cast<const uint4*>(blk->qs + g * 32 + h16 * 16);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < M) {
                __half2 h0, h1;
                memcpy(&h0, &dm_raw[r].x, 4);
                memcpy(&h1, &dm_raw[r].y, 4);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                float d1 = f0.x, mn1 = f0.y, d2 = f1.x, mn2 = f1.y;
                int shl = 2 * g, shh = 2 * g + 1;
                int32_t wl0 = (int32_t)((qv[r].x & 0x0F0F0F0Fu) | (((qhv[r].x >> shl) & 0x01010101u) << 4));
                int32_t wh0 = (int32_t)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qhv[r].x >> shh) & 0x01010101u) << 4));
                int32_t wl1 = (int32_t)((qv[r].y & 0x0F0F0F0Fu) | (((qhv[r].y >> shl) & 0x01010101u) << 4));
                int32_t wh1 = (int32_t)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qhv[r].y >> shh) & 0x01010101u) << 4));
                int32_t wl2 = (int32_t)((qv[r].z & 0x0F0F0F0Fu) | (((qhv[r].z >> shl) & 0x01010101u) << 4));
                int32_t wh2 = (int32_t)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qhv[r].z >> shh) & 0x01010101u) << 4));
                int32_t wl3 = (int32_t)((qv[r].w & 0x0F0F0F0Fu) | (((qhv[r].w >> shl) & 0x01010101u) << 4));
                int32_t wh3 = (int32_t)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qhv[r].w >> shh) & 0x01010101u) << 4));
                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if (t < B) {
                        int32_t dpl = d_udot4(wl0, (int32_t)xl[t].x, 0);
                        dpl = d_udot4(wl1, (int32_t)xl[t].y, dpl);
                        dpl = d_udot4(wl2, (int32_t)xl[t].z, dpl);
                        dpl = d_udot4(wl3, (int32_t)xl[t].w, dpl);
                        int32_t dph = d_udot4(wh0, (int32_t)xh[t].x, 0);
                        dph = d_udot4(wh1, (int32_t)xh[t].y, dph);
                        dph = d_udot4(wh2, (int32_t)xh[t].z, dph);
                        dph = d_udot4(wh3, (int32_t)xh[t].w, dph);
                        acc[r][t] = fmaf(d1 * xdl[t], (float)dpl, fmaf(d2 * xdh[t], (float)dph, acc[r][t]));
                        if (h16 == 0) acc[r][t] -= fmaf(mn1, xsl[t], mn2 * xsh[t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < M) {
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float s = warp_sum(acc[r][t]);
                    if (lane == 0) Y[(size_t)t * M + row] = s;
                }
            }
        }
    }
}

template <int WTYPE, int R>
static inline void launch_gemv_q8x_r(hipStream_t stream, const void* W, const block_q8_1* xq,
                                     float* y, int M, int K, int B, size_t smem) {
    int grid = (M + 4 * R - 1) / (4 * R);
    if constexpr (WTYPE == (int)GGMLType::Q4_K_RPK) {
        if (B == 1)      k_gemv_q4k_rpk_sudot4<1, R><<<grid, 128, smem, stream>>>((const block_q4_K_rpk*)W, xq, y, M, K, 1);
        else if (B <= 4) k_gemv_q4k_rpk_sudot4<4, R><<<grid, 128, smem, stream>>>((const block_q4_K_rpk*)W, xq, y, M, K, B);
        else             k_gemv_q4k_rpk_sudot4<8, R><<<grid, 128, smem, stream>>>((const block_q4_K_rpk*)W, xq, y, M, K, B);
    } else if constexpr (WTYPE == (int)GGMLType::Q5_K_RPK) {
        if (B == 1)      k_gemv_q5k_rpk_sudot4<1, R><<<grid, 128, smem, stream>>>((const block_q5_K_rpk*)W, xq, y, M, K, 1);
        else if (B <= 4) k_gemv_q5k_rpk_sudot4<4, R><<<grid, 128, smem, stream>>>((const block_q5_K_rpk*)W, xq, y, M, K, B);
        else             k_gemv_q5k_rpk_sudot4<8, R><<<grid, 128, smem, stream>>>((const block_q5_K_rpk*)W, xq, y, M, K, B);
    } else if constexpr (WTYPE == (int)GGMLType::Q4_K) {
        if (B == 1)      k_gemv_q4k_sudot4<1, R><<<grid, 128, smem, stream>>>((const block_q4_K*)W, xq, y, M, K, 1);
        else if (B <= 4) k_gemv_q4k_sudot4<4, R><<<grid, 128, smem, stream>>>((const block_q4_K*)W, xq, y, M, K, B);
        else             k_gemv_q4k_sudot4<8, R><<<grid, 128, smem, stream>>>((const block_q4_K*)W, xq, y, M, K, B);
    } else if constexpr (WTYPE == (int)GGMLType::Q5_K) {
        if (B == 1)      k_gemv_q5k_sudot4<1, R><<<grid, 128, smem, stream>>>((const block_q5_K*)W, xq, y, M, K, 1);
        else if (B <= 4) k_gemv_q5k_sudot4<4, R><<<grid, 128, smem, stream>>>((const block_q5_K*)W, xq, y, M, K, B);
        else             k_gemv_q5k_sudot4<8, R><<<grid, 128, smem, stream>>>((const block_q5_K*)W, xq, y, M, K, B);
    } else if constexpr (WTYPE == (int)GGMLType::Q6_K) {
        if (B == 1)      k_gemv_q6k_sudot4<1, R><<<grid, 128, smem, stream>>>((const block_q6_K*)W, xq, y, M, K, 1);
        else if (B <= 4) k_gemv_q6k_sudot4<4, R><<<grid, 128, smem, stream>>>((const block_q6_K*)W, xq, y, M, K, B);
        else             k_gemv_q6k_sudot4<8, R><<<grid, 128, smem, stream>>>((const block_q6_K*)W, xq, y, M, K, B);
    } else if constexpr (WTYPE == (int)GGMLType::Q8_0) {
        if (B == 1)      k_gemv_q8_sudot4<1, R><<<grid, 128, smem, stream>>>((const block_q8_0*)W, xq, y, M, K, 1);
        else if (B <= 4) k_gemv_q8_sudot4<4, R><<<grid, 128, smem, stream>>>((const block_q8_0*)W, xq, y, M, K, B);
        else             k_gemv_q8_sudot4<8, R><<<grid, 128, smem, stream>>>((const block_q8_0*)W, xq, y, M, K, B);
    } else if constexpr (WTYPE == (int)GGMLType::IQ4_XS) {
        if (B == 1)      k_gemv_iq4_xs_sdot4<1, R><<<grid, 128, smem, stream>>>((const block_iq4_xs*)W, xq, y, M, K, 1);
        else if (B <= 4) k_gemv_iq4_xs_sdot4<4, R><<<grid, 128, smem, stream>>>((const block_iq4_xs*)W, xq, y, M, K, B);
        else             k_gemv_iq4_xs_sdot4<8, R><<<grid, 128, smem, stream>>>((const block_iq4_xs*)W, xq, y, M, K, B);
    }
}

template <int WTYPE>
static inline void launch_gemv_q8x_typed(hipStream_t stream, const void* W, const block_q8_1* xq,
                                         float* y, int M, int K, int B) {
    if constexpr (WTYPE == (int)GGMLType::Q8_0) {
        if (M <= 512 && K >= 1024) {
            if (B == 1)      k_gemv_q8_sudot4_splitk<1, false><<<M, 128, 0, stream>>>((const block_q8_0*)W, xq, y, nullptr, M, K, 1, 0, 0);
            else if (B <= 4) k_gemv_q8_sudot4_splitk<4, false><<<M, 128, 0, stream>>>((const block_q8_0*)W, xq, y, nullptr, M, K, B, 0, 0);
            else             k_gemv_q8_sudot4_splitk<8, false><<<M, 128, 0, stream>>>((const block_q8_0*)W, xq, y, nullptr, M, K, B, 0, 0);
            return;
        }
    }
    size_t smem = (size_t)B * (K / 32) * sizeof(block_q8_1);
    if (M >= 8192)      launch_gemv_q8x_r<WTYPE, 4>(stream, W, xq, y, M, K, B, smem);
    else if (M >= 2048) launch_gemv_q8x_r<WTYPE, 2>(stream, W, xq, y, M, K, B, smem);
    else                launch_gemv_q8x_r<WTYPE, 1>(stream, W, xq, y, M, K, B, smem);
}

template <int WTYPE>
static void launch_gemv_dispatch(hipStream_t stream, const void* W, const float* x, float* y, int M, int K, int B) {
    if constexpr (WTYPE == (int)GGMLType::Q4_K || WTYPE == (int)GGMLType::Q5_K ||
                  WTYPE == (int)GGMLType::Q4_K_RPK || WTYPE == (int)GGMLType::Q5_K_RPK ||
                  WTYPE == (int)GGMLType::Q6_K || WTYPE == (int)GGMLType::IQ4_XS) {
        int n_xblks = B * (K / 32);
        block_q8_1* xq = ensure_q8_1_buf(n_xblks);
        k_quant_q8_1<<<(n_xblks + 3) / 4, 128, 0, stream>>>(x, xq, n_xblks);
        launch_gemv_q8x_typed<WTYPE>(stream, W, xq, y, M, K, B);
        return;
    }
    if constexpr (WTYPE == (int)GGMLType::Q8_0) {
        if (B >= 2 || M >= 256) {
            int n_xblks = B * (K / 32);
            block_q8_1* xq = ensure_q8_1_buf(n_xblks);
            k_quant_q8_1<<<(n_xblks + 3) / 4, 128, 0, stream>>>(x, xq, n_xblks);
            launch_gemv_q8x_typed<(int)GGMLType::Q8_0>(stream, W, xq, y, M, K, B);
            return;
        }
        if (M <= 512 && K >= 1024) {
            k_gemv_splitk<WTYPE, 1><<<M, 128, 0, stream>>>(W, x, y, M, K, 1);
            return;
        }
    }
    if constexpr (WTYPE == (int)GGMLType::F32 || WTYPE == (int)GGMLType::BF16) {
        if (M <= 512 && K >= 1024) {
            if (B == 1)      k_gemv_splitk<WTYPE, 1><<<M, 128, 0, stream>>>(W, x, y, M, K, 1);
            else if (B <= 4) k_gemv_splitk<WTYPE, 4><<<M, 128, 0, stream>>>(W, x, y, M, K, B);
            else             k_gemv_splitk<WTYPE, 8><<<M, 128, 0, stream>>>(W, x, y, M, K, B);
            return;
        }
    }
    int grid = (M + 3) / 4;
    if (B == 1) {
        k_gemv<WTYPE, 1><<<grid, 128, 0, stream>>>(W, x, y, M, K, 1);
    } else if (B <= 4) {
        k_gemv<WTYPE, 4><<<grid, 128, 0, stream>>>(W, x, y, M, K, B);
    } else {
        k_gemv<WTYPE, 8><<<grid, 128, 0, stream>>>(W, x, y, M, K, B);
    }
}

void hip_linear(
    rocblas_handle rb,
    hipStream_t stream,
    const void* W,
    GGMLType w_type,
    const float* x,
    float* y,
    int M,
    int K,
    int B,
    void* scratch_fp16,
    size_t scratch_bytes) {
    if (B <= 8 || scratch_fp16 == nullptr || rb == nullptr) {
        // Keep LDS X staging <= 48 KB (chunk B <= 8; for K=8192 chunk <= 4)
        size_t one_tok_smem = (size_t)(K / 32) * sizeof(block_q8_1);
        int max_bc = (one_tok_smem > 0) ? std::max(1, std::min(8, (int)(49152 / one_tok_smem))) : 8;
        for (int b0 = 0; b0 < B; b0 += max_bc) {
            int bc = std::min(max_bc, B - b0);
            const float* xb = x + (size_t)b0 * K;
            float* yb = y + (size_t)b0 * M;
            switch (w_type) {
                case GGMLType::Q8_0:     launch_gemv_dispatch<(int)GGMLType::Q8_0>(stream, W, xb, yb, M, K, bc); break;
                case GGMLType::Q4_K:     launch_gemv_dispatch<(int)GGMLType::Q4_K>(stream, W, xb, yb, M, K, bc); break;
                case GGMLType::Q5_K:     launch_gemv_dispatch<(int)GGMLType::Q5_K>(stream, W, xb, yb, M, K, bc); break;
                case GGMLType::Q4_K_RPK: launch_gemv_dispatch<(int)GGMLType::Q4_K_RPK>(stream, W, xb, yb, M, K, bc); break;
                case GGMLType::Q5_K_RPK: launch_gemv_dispatch<(int)GGMLType::Q5_K_RPK>(stream, W, xb, yb, M, K, bc); break;
                case GGMLType::Q6_K:     launch_gemv_dispatch<(int)GGMLType::Q6_K>(stream, W, xb, yb, M, K, bc); break;
                case GGMLType::IQ4_XS:   launch_gemv_dispatch<(int)GGMLType::IQ4_XS>(stream, W, xb, yb, M, K, bc); break;
                case GGMLType::BF16:     launch_gemv_dispatch<(int)GGMLType::BF16>(stream, W, xb, yb, M, K, bc); break;
                case GGMLType::F32:      launch_gemv_dispatch<(int)GGMLType::F32>(stream, W, xb, yb, M, K, bc);  break;
                default: fprintf(stderr, "hip_linear: unsupported w_type %d\n", (int)w_type); std::abort();
            }
        }
        return;
    }

    // Prefill path (B > 8): convert X -> FP16, dequant W chunks -> FP16, call rocblas_gemm_ex (F16*F16 -> F32)!
    size_t x_f16_bytes = ((size_t)B * K * 2 + 255) & ~255ULL;
    if (x_f16_bytes + (size_t)K * 2 * 64 > scratch_bytes) {
        // Fallback to GEMV if scratch is too small
        hip_linear(nullptr, stream, W, w_type, x, y, M, K, B, nullptr, 0);
        return;
    }

    __half* x_f16 = reinterpret_cast<__half*>(scratch_fp16);
    __half* w_f16 = reinterpret_cast<__half*>((uint8_t*)scratch_fp16 + x_f16_bytes);
    size_t avail_w_elems = (scratch_bytes - x_f16_bytes) / 2;
    int max_m_chunk = (int)std::min<size_t>(M, avail_w_elems / K);

    // Cast X [B, K] to FP16
    size_t nx = (size_t)B * K;
    k_cast_f32_to_f16<<<(nx + 255) / 256, 256, 0, stream>>>(x, x_f16, nx);

    ROCBLAS_CHECK(rocblas_set_stream(rb, stream));
    const float alpha = 1.0f, beta = 0.0f;
    const size_t row_bytes = ggml_row_bytes(w_type, K);

    for (int m0 = 0; m0 < M; m0 += max_m_chunk) {
        int mc = std::min(max_m_chunk, M - m0);
        const uint8_t* W_sub = reinterpret_cast<const uint8_t*>(W) + (size_t)m0 * row_bytes;

        switch (w_type) {
            case GGMLType::Q8_0: {
                size_t nb = (size_t)mc * (K / 32);
                k_dequant_q8_0_to_f16<<<(nb * 32 + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const block_q8_0*>(W_sub), w_f16, nb);
                break;
            }
            case GGMLType::Q4_K: {
                size_t nb = (size_t)mc * (K / 256);
                k_dequant_q4_k_to_f16<<<nb, 32, 0, stream>>>(
                    reinterpret_cast<const block_q4_K*>(W_sub), w_f16, nb);
                break;
            }
            case GGMLType::Q5_K: {
                size_t nb = (size_t)mc * (K / 256);
                k_dequant_q5_k_to_f16<<<nb, 32, 0, stream>>>(
                    reinterpret_cast<const block_q5_K*>(W_sub), w_f16, nb);
                break;
            }
            case GGMLType::Q4_K_RPK: {
                size_t nb = (size_t)mc * (K / 256);
                k_dequant_q4_k_rpk_to_f16<<<nb, 32, 0, stream>>>(
                    reinterpret_cast<const block_q4_K_rpk*>(W_sub), w_f16, nb);
                break;
            }
            case GGMLType::Q5_K_RPK: {
                size_t nb = (size_t)mc * (K / 256);
                k_dequant_q5_k_rpk_to_f16<<<nb, 32, 0, stream>>>(
                    reinterpret_cast<const block_q5_K_rpk*>(W_sub), w_f16, nb);
                break;
            }
            case GGMLType::Q6_K: {
                size_t nb = (size_t)mc * (K / 256);
                k_dequant_q6_k_to_f16<<<nb, 32, 0, stream>>>(
                    reinterpret_cast<const block_q6_K*>(W_sub), w_f16, nb);
                break;
            }
            case GGMLType::IQ4_XS: {
                size_t nb = (size_t)mc * (K / 256);
                k_dequant_iq_to_f16<(uint32_t)GGMLType::IQ4_XS><<<(nb + 3) / 4, 128, 0, stream>>>(W_sub, w_f16, nb);
                break;
            }
            case GGMLType::BF16: {
                size_t nw = (size_t)mc * K;
                k_cast_bf16_to_f16<<<(nw + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(W_sub), w_f16, nw);
                break;
            }
            case GGMLType::F32: {
                size_t nw = (size_t)mc * K;
                k_cast_f32_to_f16<<<(nw + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const float*>(W_sub), w_f16, nw);
                break;
            }
            default: std::abort();
        }

        // Column-major: Y_sub(mc x B, ld=M) = W_sub^T(mc x K, ld=K) * X(K x B, ld=K)
        ROCBLAS_CHECK(rocblas_gemm_ex(
            rb,
            rocblas_operation_transpose, rocblas_operation_none,
            mc, B, K,
            &alpha,
            w_f16, rocblas_datatype_f16_r, K,
            x_f16, rocblas_datatype_f16_r, K,
            &beta,
            y + m0, rocblas_datatype_f32_r, M,
            y + m0, rocblas_datatype_f32_r, M,
            rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard, 0, 0));
    }
}

void hip_linear_prequant(
    hipStream_t stream,
    const void* W,
    GGMLType w_type,
    float* y,
    int M,
    int K,
    int B) {
    block_q8_1* xq = ensure_q8_1_buf((size_t)B * (K / 32));
    switch (w_type) {
        case GGMLType::Q4_K_RPK: launch_gemv_q8x_typed<(int)GGMLType::Q4_K_RPK>(stream, W, xq, y, M, K, B); break;
        case GGMLType::Q5_K_RPK: launch_gemv_q8x_typed<(int)GGMLType::Q5_K_RPK>(stream, W, xq, y, M, K, B); break;
        case GGMLType::Q4_K:     launch_gemv_q8x_typed<(int)GGMLType::Q4_K>(stream, W, xq, y, M, K, B); break;
        case GGMLType::Q5_K:     launch_gemv_q8x_typed<(int)GGMLType::Q5_K>(stream, W, xq, y, M, K, B); break;
        case GGMLType::Q6_K:     launch_gemv_q8x_typed<(int)GGMLType::Q6_K>(stream, W, xq, y, M, K, B); break;
        case GGMLType::Q8_0:     launch_gemv_q8x_typed<(int)GGMLType::Q8_0>(stream, W, xq, y, M, K, B); break;
        case GGMLType::IQ4_XS:   launch_gemv_q8x_typed<(int)GGMLType::IQ4_XS>(stream, W, xq, y, M, K, B); break;
        default: fprintf(stderr, "hip_linear_prequant: unsupported w_type %d\n", (int)w_type); std::abort();
    }
}

// ============================================================================
// Grouped Dense GEMV: 1 grid launch for multiple matrices sharing input x[B, K]!
// ============================================================================
struct GroupedMatArg {
    const void* W;
    float*      Y;
    int         M;
    int         blk_start;
    int         blk_end;
    int         is_bf16;
};

struct GroupedGemvPack {
    GroupedMatArg mats[6];
    int           n_mats;
};

template <int QTYPE, int MAX_B, int R>
__global__ void k_gemv_grouped_q_bf16(
    GroupedGemvPack pack,
    const float* __restrict__ X_f32,
    const block_q8_1* __restrict__ X_q8,
    int K, int B) {
    int bid = (int)blockIdx.x;
    int mi = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (i < pack.n_mats && bid >= pack.mats[i].blk_start && bid < pack.mats[i].blk_end) {
            mi = i;
        }
    }
    const GroupedMatArg m = pack.mats[mi];
    const int local_bid = bid - m.blk_start;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (m.is_bf16) {
        // 128-bit BF16 GEMV (4 rows/block, 8 BF16s per lane per step -> 256 elems/step!)
        const int row = local_bid * 4 + warp;
        if (row >= m.M) return;
        const uint16_t* wrow = reinterpret_cast<const uint16_t*>(m.W) + (size_t)row * K;
        float acc[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[t] = 0.0f;
        for (int col = lane * 8; col < K; col += 256) {
            uint4 wv = *reinterpret_cast<const uint4*>(wrow + col);
            float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
            float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
            float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
            float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
            float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    const float* xt = X_f32 + (size_t)t * K + col;
                    float4 x0 = *reinterpret_cast<const float4*>(xt);
                    float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                    float a = acc[t];
                    a = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, a))));
                    a = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, a))));
                    acc[t] = a;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                float s = warp_sum(acc[t]);
                if (lane == 0) m.Y[(size_t)t * m.M + row] = s;
            }
        }
        return;
    }

    // Quantized QTYPE path with LDS X staging + R-row ILP (uniform per block!)
    const int nb32 = K >> 5;
    extern __shared__ uint8_t smem_raw[];
    block_q8_1* sX = reinterpret_cast<block_q8_1*>(smem_raw);
    d_stage_x_lds(X_q8, sX, B, nb32);

    const int row_base = (local_bid * 4 + warp) * R;
    if (row_base >= m.M) return;

    float acc[R][MAX_B];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    if constexpr (QTYPE == (int)GGMLType::Q4_K_RPK || QTYPE == (int)GGMLType::Q5_K_RPK) {
        const int nb       = K >> 8;
        const int blk_lane = lane >> 3;
        const int sub      = lane & 7;
        const int g        = sub >> 1;
        const int h16      = sub & 1;
        const int shl = 2 * g, shh = 2 * g + 1;
        for (int b = blk_lane; b < nb; b += 4) {
            int b_lo = b * 8 + 2 * g;
            int b_hi = b_lo + 1;
            uint4 xl[MAX_B], xh[MAX_B];
            float xdl[MAX_B], xdh[MAX_B], xsl[MAX_B], xsh[MAX_B];
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    const block_q8_1* xlo = sX + t * nb32 + b_lo;
                    const block_q8_1* xhi = sX + t * nb32 + b_hi;
                    memcpy(&xl[t], xlo->qs + h16 * 16, 16);
                    memcpy(&xh[t], xhi->qs + h16 * 16, 16);
                    xdl[t] = xlo->d; xdh[t] = xhi->d;
                    xsl[t] = xlo->s; xsh[t] = xhi->s;
                }
            }
            uint2 dm_raw[R];
            uint4 qv[R], qhv[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row_base + r;
                if (row < m.M) {
                    if constexpr (QTYPE == (int)GGMLType::Q4_K_RPK) {
                        const block_q4_K_rpk* blk = reinterpret_cast<const block_q4_K_rpk*>(m.W) + (size_t)row * nb + b;
                        dm_raw[r] = *reinterpret_cast<const uint2*>(blk->dm + 4 * g);
                        qv[r]     = *reinterpret_cast<const uint4*>(blk->qs + g * 32 + h16 * 16);
                    } else {
                        const block_q5_K_rpk* blk = reinterpret_cast<const block_q5_K_rpk*>(m.W) + (size_t)row * nb + b;
                        dm_raw[r] = *reinterpret_cast<const uint2*>(blk->dm + 4 * g);
                        qhv[r]    = *reinterpret_cast<const uint4*>(blk->qh + h16 * 16);
                        qv[r]     = *reinterpret_cast<const uint4*>(blk->qs + g * 32 + h16 * 16);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row_base + r;
                if (row < m.M) {
                    __half2 h0, h1; memcpy(&h0, &dm_raw[r].x, 4); memcpy(&h1, &dm_raw[r].y, 4);
                    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                    float d1 = f0.x, mn1 = f0.y, d2 = f1.x, mn2 = f1.y;
                    int32_t wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3;
                    if constexpr (QTYPE == (int)GGMLType::Q4_K_RPK) {
                        wl0 = (int32_t)(qv[r].x & 0x0F0F0F0Fu); wh0 = (int32_t)((qv[r].x >> 4) & 0x0F0F0F0Fu);
                        wl1 = (int32_t)(qv[r].y & 0x0F0F0F0Fu); wh1 = (int32_t)((qv[r].y >> 4) & 0x0F0F0F0Fu);
                        wl2 = (int32_t)(qv[r].z & 0x0F0F0F0Fu); wh2 = (int32_t)((qv[r].z >> 4) & 0x0F0F0F0Fu);
                        wl3 = (int32_t)(qv[r].w & 0x0F0F0F0Fu); wh3 = (int32_t)((qv[r].w >> 4) & 0x0F0F0F0Fu);
                    } else {
                        wl0 = (int32_t)((qv[r].x & 0x0F0F0F0Fu) | (((qhv[r].x >> shl) & 0x01010101u) << 4));
                        wh0 = (int32_t)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qhv[r].x >> shh) & 0x01010101u) << 4));
                        wl1 = (int32_t)((qv[r].y & 0x0F0F0F0Fu) | (((qhv[r].y >> shl) & 0x01010101u) << 4));
                        wh1 = (int32_t)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qhv[r].y >> shh) & 0x01010101u) << 4));
                        wl2 = (int32_t)((qv[r].z & 0x0F0F0F0Fu) | (((qhv[r].z >> shl) & 0x01010101u) << 4));
                        wh2 = (int32_t)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qhv[r].z >> shh) & 0x01010101u) << 4));
                        wl3 = (int32_t)((qv[r].w & 0x0F0F0F0Fu) | (((qhv[r].w >> shl) & 0x01010101u) << 4));
                        wh3 = (int32_t)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qhv[r].w >> shh) & 0x01010101u) << 4));
                    }
                    #pragma unroll
                    for (int t = 0; t < MAX_B; ++t) {
                        if (t < B) {
                            int32_t dpl = d_udot4(wl0, (int32_t)xl[t].x, 0);
                            dpl = d_udot4(wl1, (int32_t)xl[t].y, dpl);
                            dpl = d_udot4(wl2, (int32_t)xl[t].z, dpl);
                            dpl = d_udot4(wl3, (int32_t)xl[t].w, dpl);
                            int32_t dph = d_udot4(wh0, (int32_t)xh[t].x, 0);
                            dph = d_udot4(wh1, (int32_t)xh[t].y, dph);
                            dph = d_udot4(wh2, (int32_t)xh[t].z, dph);
                            dph = d_udot4(wh3, (int32_t)xh[t].w, dph);
                            acc[r][t] = fmaf(d1 * xdl[t], (float)dpl, fmaf(d2 * xdh[t], (float)dph, acc[r][t]));
                            if (h16 == 0) acc[r][t] -= fmaf(mn1, xsl[t], mn2 * xsh[t]);
                        }
                    }
                }
            }
        }
    } else if constexpr (QTYPE == (int)GGMLType::IQ4_XS) {
        const int nb       = K >> 8;
        const int blk_lane = lane >> 3;
        const int ib32     = lane & 7;
        auto map4 = [](uint32_t q4, int32_t& wl, int32_t& wh) {
            wl = (int32_t)(((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >>  0) & 0xF])       |
                           ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >>  8) & 0xF] <<  8) |
                           ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 16) & 0xF] << 16) |
                           ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 24) & 0xF] << 24));
            wh = (int32_t)(((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >>  4) & 0xF])       |
                           ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 12) & 0xF] <<  8) |
                           ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 20) & 0xF] << 16) |
                           ((uint32_t)(uint8_t)d_kvalues_iq4nl[(q4 >> 28) & 0xF] << 24));
        };
        for (int b = blk_lane; b < nb; b += 4) {
            int blk32 = b * 8 + ib32;
            uint4 xl[MAX_B], xh[MAX_B];
            float xd[MAX_B];
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    const block_q8_1* xb = sX + t * nb32 + blk32;
                    memcpy(&xl[t], xb->qs +  0, 16);
                    memcpy(&xh[t], xb->qs + 16, 16);
                    xd[t] = xb->d;
                }
            }
            uint4 qv[R];
            float wd[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row_base + r;
                if (row < m.M) {
                    const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(m.W) + (size_t)row * nb + b;
                    int ls = ((blk->scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0F) |
                             (((blk->scales_h >> (2 * ib32)) & 3) << 4);
                    wd[r] = d_fp16_to_fp32(blk->d) * (float)(ls - 32);
                    memcpy(&qv[r], blk->qs + ib32 * 16, 16);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row_base + r;
                if (row < m.M) {
                    int32_t wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3;
                    map4(qv[r].x, wl0, wh0); map4(qv[r].y, wl1, wh1);
                    map4(qv[r].z, wl2, wh2); map4(qv[r].w, wl3, wh3);
                    #pragma unroll
                    for (int t = 0; t < MAX_B; ++t) {
                        if (t < B) {
                            int32_t dp = d_sdot4(wl0, (int32_t)xl[t].x, 0);
                            dp = d_sdot4(wh0, (int32_t)xh[t].x, dp);
                            dp = d_sdot4(wl1, (int32_t)xl[t].y, dp);
                            dp = d_sdot4(wh1, (int32_t)xh[t].y, dp);
                            dp = d_sdot4(wl2, (int32_t)xl[t].z, dp);
                            dp = d_sdot4(wh2, (int32_t)xh[t].z, dp);
                            dp = d_sdot4(wl3, (int32_t)xl[t].w, dp);
                            dp = d_sdot4(wh3, (int32_t)xh[t].w, dp);
                            acc[r][t] = fmaf(wd[r] * xd[t], (float)dp, acc[r][t]);
                        }
                    }
                }
            }
        }
    } else if constexpr (QTYPE == (int)GGMLType::Q6_K) {
        const int nb       = K >> 8;
        const int blk_lane = lane >> 3;
        const int sub      = lane & 7;
        const int n        = sub >> 2;
        const int q32      = (sub >> 1) & 1;
        const int is       = sub & 1;
        auto unpack6 = [&](uint32_t ql, uint32_t qh, int32_t& wa, int32_t& wb) {
            uint32_t ua = (ql & 0x0F0F0F0Fu) | (((qh >> (q32 * 2)) & 0x03030303u) << 4);
            uint32_t ub = ((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> (q32 * 2 + 4)) & 0x03030303u) << 4);
            wa = (int32_t)((ua & 0x1F1F1F1Fu) | (((~ua) & 0x20202020u) * 7u));
            wb = (int32_t)((ub & 0x1F1F1F1Fu) | (((~ub) & 0x20202020u) * 7u));
        };
        for (int b = blk_lane; b < nb; b += 4) {
            int blk_a = b * 8 + n * 4 + q32;
            int blk_b = blk_a + 2;
            uint4 xva[MAX_B], xvb[MAX_B];
            float xda[MAX_B], xdb[MAX_B];
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    const block_q8_1* xa = sX + t * nb32 + blk_a;
                    const block_q8_1* xb = sX + t * nb32 + blk_b;
                    memcpy(&xva[t], xa->qs + is * 16, 16);
                    memcpy(&xvb[t], xb->qs + is * 16, 16);
                    xda[t] = xa->d; xdb[t] = xb->d;
                }
            }
            uint4 qlv[R], qhv[R];
            float sa[R], sb[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row_base + r;
                if (row < m.M) {
                    const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(m.W) + (size_t)row * nb + b;
                    float d = d_fp16_to_fp32(blk->d);
                    memcpy(&qlv[r], blk->ql + n * 64 + q32 * 32 + is * 16, 16);
                    memcpy(&qhv[r], blk->qh + n * 32 + is * 16, 16);
                    const int8_t* sc = blk->scales + n * 8;
                    sa[r] = d * (float)sc[is + q32 * 2];
                    sb[r] = d * (float)sc[is + q32 * 2 + 4];
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row_base + r;
                if (row < m.M) {
                    int32_t wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3;
                    unpack6(qlv[r].x, qhv[r].x, wa0, wb0);
                    unpack6(qlv[r].y, qhv[r].y, wa1, wb1);
                    unpack6(qlv[r].z, qhv[r].z, wa2, wb2);
                    unpack6(qlv[r].w, qhv[r].w, wa3, wb3);
                    #pragma unroll
                    for (int t = 0; t < MAX_B; ++t) {
                        if (t < B) {
                            int32_t dpa = d_sdot4(wa0, (int32_t)xva[t].x, 0);
                            dpa = d_sdot4(wa1, (int32_t)xva[t].y, dpa);
                            dpa = d_sdot4(wa2, (int32_t)xva[t].z, dpa);
                            dpa = d_sdot4(wa3, (int32_t)xva[t].w, dpa);
                            int32_t dpb = d_sdot4(wb0, (int32_t)xvb[t].x, 0);
                            dpb = d_sdot4(wb1, (int32_t)xvb[t].y, dpb);
                            dpb = d_sdot4(wb2, (int32_t)xvb[t].z, dpb);
                            dpb = d_sdot4(wb3, (int32_t)xvb[t].w, dpb);
                            acc[r][t] = fmaf(sa[r] * xda[t], (float)dpa, fmaf(sb[r] * xdb[t], (float)dpb, acc[r][t]));
                        }
                    }
                }
            }
        }
    } else if constexpr (QTYPE == (int)GGMLType::Q8_0) {
        const int blk_lane = lane >> 1;
        const int h16      = lane & 1;
        for (int b = blk_lane; b < nb32; b += 16) {
            uint4 xv[MAX_B];
            float xd[MAX_B];
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    const block_q8_1* xb = sX + t * nb32 + b;
                    memcpy(&xv[t], xb->qs + h16 * 16, 16);
                    xd[t] = xb->d;
                }
            }
            uint4 wv[R];
            float wd[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row_base + r;
                if (row < m.M) {
                    const block_q8_0* wb = reinterpret_cast<const block_q8_0*>(m.W) + (size_t)row * nb32 + b;
                    wd[r] = d_fp16_to_fp32(wb->d);
                    memcpy(&wv[r], wb->qs + h16 * 16, 16);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row_base + r;
                if (row < m.M) {
                    #pragma unroll
                    for (int t = 0; t < MAX_B; ++t) {
                        if (t < B) {
                            int32_t dp = d_sdot4((int32_t)wv[r].x, (int32_t)xv[t].x, 0);
                            dp = d_sdot4((int32_t)wv[r].y, (int32_t)xv[t].y, dp);
                            dp = d_sdot4((int32_t)wv[r].z, (int32_t)xv[t].z, dp);
                            dp = d_sdot4((int32_t)wv[r].w, (int32_t)xv[t].w, dp);
                            acc[r][t] = fmaf(wd[r] * xd[t], (float)dp, acc[r][t]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < m.M) {
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float s = warp_sum(acc[r][t]);
                    if (lane == 0) m.Y[(size_t)t * m.M + row] = s;
                }
            }
        }
    }
}

template <int QTYPE, int R>
static inline void launch_grouped_q_bf16_r(
    hipStream_t stream, const GroupedGemvPack& pack, int total_blks,
    const float* x, const block_q8_1* xq, int K, int B, size_t smem) {
    if (B == 1)      k_gemv_grouped_q_bf16<QTYPE, 1, R><<<total_blks, 128, smem, stream>>>(pack, x, xq, K, 1);
    else if (B <= 4) k_gemv_grouped_q_bf16<QTYPE, 4, R><<<total_blks, 128, smem, stream>>>(pack, x, xq, K, B);
    else             k_gemv_grouped_q_bf16<QTYPE, 8, R><<<total_blks, 128, smem, stream>>>(pack, x, xq, K, B);
}

void hip_linear_grouped(
    rocblas_handle rb,
    hipStream_t stream,
    const float* x,
    int K,
    int B,
    const LinearGroupItem* items,
    int n_items,
    void* scratch_fp16,
    size_t scratch_bytes) {
    if (n_items <= 0) return;
    if (B > 8 || n_items > 6 || (K & 255) != 0) {
        for (int i = 0; i < n_items; ++i) {
            hip_linear(rb, stream, items[i].W, items[i].w_type, x, items[i].y,
                       items[i].M, K, B, scratch_fp16, scratch_bytes);
        }
        return;
    }

    // Check if all non-BF16 matrices share one supported QTYPE
    GGMLType qtype = GGMLType::BF16;
    bool can_single_launch = true;
    int max_q_m = 0;
    for (int i = 0; i < n_items; ++i) {
        GGMLType t = items[i].w_type;
        if (t == GGMLType::BF16) continue;
        if (t == GGMLType::Q4_K_RPK || t == GGMLType::Q5_K_RPK ||
            t == GGMLType::Q6_K || t == GGMLType::IQ4_XS || t == GGMLType::Q8_0) {
            if (qtype == GGMLType::BF16) qtype = t;
            else if (qtype != t) { can_single_launch = false; break; }
            if (items[i].M > max_q_m) max_q_m = items[i].M;
        } else {
            can_single_launch = false;
            break;
        }
    }

    size_t smem = (qtype == GGMLType::BF16) ? 0 : ((size_t)B * (K / 32) * sizeof(block_q8_1));
    if (!can_single_launch || smem > 49152) {
        // Fallback: single Q8_1 quant + per-item prequant/hip_linear
        bool has_q = false;
        for (int i = 0; i < n_items; ++i) {
            if (items[i].w_type != GGMLType::BF16 && items[i].w_type != GGMLType::F32) has_q = true;
        }
        if (has_q && smem <= 49152) {
            int n_xblks = B * (K / 32);
            block_q8_1* xq = ensure_q8_1_buf(n_xblks);
            k_quant_q8_1<<<(n_xblks + 3) / 4, 128, 0, stream>>>(x, xq, n_xblks);
            for (int i = 0; i < n_items; ++i) {
                if (items[i].w_type == GGMLType::BF16 || items[i].w_type == GGMLType::F32) {
                    hip_linear(rb, stream, items[i].W, items[i].w_type, x, items[i].y,
                               items[i].M, K, B, scratch_fp16, scratch_bytes);
                } else {
                    hip_linear_prequant(stream, items[i].W, items[i].w_type, items[i].y, items[i].M, K, B);
                }
            }
        } else {
            for (int i = 0; i < n_items; ++i) {
                hip_linear(rb, stream, items[i].W, items[i].w_type, x, items[i].y,
                           items[i].M, K, B, scratch_fp16, scratch_bytes);
            }
        }
        return;
    }

    int R = (max_q_m >= 8192) ? 4 : 2;
    GroupedGemvPack pack{};
    pack.n_mats = n_items;
    int cur_blk = 0;
    for (int i = 0; i < n_items; ++i) {
        bool is_bf = (items[i].w_type == GGMLType::BF16);
        int rows_per_blk = is_bf ? 4 : (4 * R);
        int nblks = (items[i].M + rows_per_blk - 1) / rows_per_blk;
        pack.mats[i].W         = items[i].W;
        pack.mats[i].Y         = items[i].y;
        pack.mats[i].M         = items[i].M;
        pack.mats[i].blk_start = cur_blk;
        pack.mats[i].blk_end   = cur_blk + nblks;
        pack.mats[i].is_bf16   = is_bf ? 1 : 0;
        cur_blk += nblks;
    }

    if (qtype == GGMLType::BF16) {
        // Pure-BF16 grouped launch (zero k_quant_q8_1, zero LDS!)
        launch_grouped_q_bf16_r<(int)GGMLType::Q8_0, 2>(stream, pack, cur_blk, x, nullptr, K, B, 0);
        return;
    }

    int n_xblks = B * (K / 32);
    block_q8_1* xq = ensure_q8_1_buf(n_xblks);
    k_quant_q8_1<<<(n_xblks + 3) / 4, 128, 0, stream>>>(x, xq, n_xblks);

    auto dispatch_r = [&](auto type_tag) {
        constexpr int QT = decltype(type_tag)::value;
        if (R == 4) launch_grouped_q_bf16_r<QT, 4>(stream, pack, cur_blk, x, xq, K, B, smem);
        else        launch_grouped_q_bf16_r<QT, 2>(stream, pack, cur_blk, x, xq, K, B, smem);
    };
    switch (qtype) {
        case GGMLType::Q4_K_RPK: dispatch_r(std::integral_constant<int, (int)GGMLType::Q4_K_RPK>{}); break;
        case GGMLType::Q5_K_RPK: dispatch_r(std::integral_constant<int, (int)GGMLType::Q5_K_RPK>{}); break;
        case GGMLType::Q6_K:     dispatch_r(std::integral_constant<int, (int)GGMLType::Q6_K>{}); break;
        case GGMLType::IQ4_XS:   dispatch_r(std::integral_constant<int, (int)GGMLType::IQ4_XS>{}); break;
        case GGMLType::Q8_0:     dispatch_r(std::integral_constant<int, (int)GGMLType::Q8_0>{}); break;
        default: std::abort();
    }
}

// ============================================================================
// Hyper-Connection Kernels
// ============================================================================

__global__ void k_hc_init(const float* __restrict__ embd, float* __restrict__ res_hc, int n_embd, int hc, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * hc * n_embd;
    if (idx >= total) return;
    int d = idx % n_embd;
    int b = idx / (hc * n_embd);
    res_hc[idx] = embd[b * n_embd + d];
}

void hip_hc_init(hipStream_t stream, const float* embd, float* res_hc, int n_embd, int hc, int B) {
    int total = B * hc * n_embd;
    k_hc_init<<<(total + 255) / 256, 256, 0, stream>>>(embd, res_hc, n_embd, hc, B);
}

__global__ void k_hc_norm(const float* __restrict__ res_hc, const float* __restrict__ gamma,
                          float* __restrict__ xn, int n_embd, int hc, float eps) {
    // 1 block (256 threads) per (token b, stream c)
    int sc = blockIdx.x;
    int b  = sc / hc;
    int c  = sc % hc;
    const float* x = res_hc + ((size_t)b * hc + c) * n_embd;
    const float* g = gamma  + (size_t)c * n_embd;
    float* out     = xn     + ((size_t)b * hc + c) * n_embd;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    // Block reduction (8 waves)
    __shared__ float smem[8];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        out[i] = x[i] * inv * g[i];
    }
}

void hip_hc_norm(hipStream_t stream, const float* res_hc, const float* gamma, float* xn,
                 int n_embd, int hc, int B, float eps) {
    k_hc_norm<<<B * hc, 256, 0, stream>>>(res_hc, gamma, xn, n_embd, hc, eps);
}

__global__ void k_hc_scale_silu_split(const float* __restrict__ lo_inject,
                                      float* __restrict__ lo, float* __restrict__ inject,
                                      int hc_lr, int hc, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = hc_lr + hc;
    if (idx >= B * stride) return;
    int b = idx / stride;
    int j = idx % stride;
    float v = lo_inject[idx] * (1.0f / (float)hc);
    if (j < hc_lr) {
        lo[b * hc_lr + j] = d_silu(v);
    } else {
        inject[b * hc + (j - hc_lr)] = v;
    }
}

void hip_hc_scale_silu_split(hipStream_t stream, const float* lo_inject, float* lo, float* inject,
                             int hc_lr, int hc, int B) {
    int total = B * (hc_lr + hc);
    k_hc_scale_silu_split<<<(total + 255) / 256, 256, 0, stream>>>(lo_inject, lo, inject, hc_lr, hc, B);
}

__global__ void k_scale_silu(float* x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d_silu(x[i] * scale);
}

void hip_scale_silu(hipStream_t stream, float* x, int n, float scale) {
    k_scale_silu<<<(n + 255) / 256, 256, 0, stream>>>(x, n, scale);
}

template <bool INTERLEAVED>
__global__ void k_hc_pre_gated(const float* __restrict__ xn, const float* __restrict__ gate,
                               float* __restrict__ mixed, int n_embd, int hc, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * n_embd) return;
    int b = idx / n_embd;
    int d = idx % n_embd;
    float sum = 0.0f;
    const float* xnb = xn + (size_t)b * hc * n_embd + d;
    if constexpr (INTERLEAVED) {
        const float* gtb = gate + (size_t)b * hc * n_embd + (size_t)d * hc;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < hc) sum += xnb[c * n_embd] * d_sigmoid(gtb[c]);
        }
    } else {
        const float* gtb = gate + (size_t)b * hc * n_embd + d;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < hc) sum += xnb[c * n_embd] * d_sigmoid(gtb[c * n_embd]);
        }
    }
    mixed[idx] = sum * (1.0f / (float)hc);
}

void hip_hc_pre_gated(hipStream_t stream, const float* xn, const float* gate, float* mixed,
                      int n_embd, int hc, int B, bool gate_interleaved) {
    int total = B * n_embd;
    if (gate_interleaved)
        k_hc_pre_gated<true><<<(total + 255) / 256, 256, 0, stream>>>(xn, gate, mixed, n_embd, hc, B);
    else
        k_hc_pre_gated<false><<<(total + 255) / 256, 256, 0, stream>>>(xn, gate, mixed, n_embd, hc, B);
}

void hip_hc_down_inject_fused(hipStream_t stream, const void* w_di_q8, const float* xn,
                              float* lo, float* inject, int hc_lr, int hc, int hc_dim, int B) {
    int n_xblks = B * (hc_dim / 32);
    block_q8_1* xq = ensure_q8_1_buf(n_xblks);
    k_quant_q8_1<<<(n_xblks + 3) / 4, 128, 0, stream>>>(xn, xq, n_xblks);
    int M = hc_lr + hc;
    if (B == 1)      k_gemv_q8_sudot4_splitk<1, true><<<M, 128, 0, stream>>>((const block_q8_0*)w_di_q8, xq, lo, inject, M, hc_dim, 1, hc_lr, hc);
    else if (B <= 4) k_gemv_q8_sudot4_splitk<4, true><<<M, 128, 0, stream>>>((const block_q8_0*)w_di_q8, xq, lo, inject, M, hc_dim, B, hc_lr, hc);
    else             k_gemv_q8_sudot4_splitk<8, true><<<M, 128, 0, stream>>>((const block_q8_0*)w_di_q8, xq, lo, inject, M, hc_dim, B, hc_lr, hc);
}

// Fused HC up (Q8_0 [4*2048 x 256]) + sigmoid(gate) * xn + mean over 4 streams -> mixed[B, 2048]!
// Uses RDNA4 sudot4 on quantized lo[256] (8 blocks -> 1 single pass per stream, 100% in registers!)
template <int MAX_B>
__global__ void k_hc_up_pre_gated_sudot4(
    const block_q8_0* __restrict__ w_up, // [8192, 8 blocks]
    const block_q8_1* __restrict__ lo_q, // [B, 8 blocks]
    const float* __restrict__ xn,        // [B, 4, 2048]
    float* __restrict__ mixed,           // [B, 2048]
    int n_embd, int hc, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d    = blockIdx.x * 4 + warp;
    if (d >= n_embd) return;

    // 8 blocks of 32 = 256 elements -> 4 lanes/block (8 int8/lane = 2 int32/lane) -> ALL 8 blocks in ONE step!
    const int blk = lane >> 2;    // 0..7
    const int e0  = (lane & 3) * 8;

    int32_t x0[MAX_B], x1[MAX_B];
    float   xd[MAX_B], out_sum[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        out_sum[t] = 0.0f;
        if (t < B) {
            const block_q8_1* xb = lo_q + (size_t)t * 8 + blk;
            xd[t] = xb->d;
            memcpy(&x0[t], xb->qs + e0, 4);
            memcpy(&x1[t], xb->qs + e0 + 4, 4);
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * n_embd + d;
        const block_q8_0* wb = w_up + (size_t)row * 8 + blk;
        float wd = d_fp16_to_fp32(wb->d);
        int32_t w0, w1;
        memcpy(&w0, wb->qs + e0, 4);
        memcpy(&w1, wb->qs + e0 + 4, 4);
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                int32_t dp = __builtin_amdgcn_sudot4(true, w0, true, x0[t], 0, false);
                dp = __builtin_amdgcn_sudot4(true, w1, true, x1[t], dp, false);
                float g = warp_sum(wd * xd[t] * (float)dp);
                if (lane == 0) {
                    out_sum[t] += xn[((size_t)t * hc + c) * n_embd + d] * d_sigmoid(g);
                }
            }
        }
    }

    if (lane == 0) {
        const float inv_hc = 1.0f / (float)hc;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) mixed[(size_t)t * n_embd + d] = out_sum[t] * inv_hc;
        }
    }
}

void hip_hc_up_pre_gated(hipStream_t stream, const void* w_up_q8, const float* lo,
                         const float* xn, float* mixed, int n_embd, int hc, int hc_lr, int B) {
    int n_xblks = B * (hc_lr / 32);
    block_q8_1* xq = ensure_q8_1_buf(n_xblks);
    k_quant_q8_1<<<(n_xblks + 3) / 4, 128, 0, stream>>>(lo, xq, n_xblks);
    int grid = (n_embd + 3) / 4;
    if (B == 1)      k_hc_up_pre_gated_sudot4<1><<<grid, 128, 0, stream>>>((const block_q8_0*)w_up_q8, xq, xn, mixed, n_embd, hc, 1);
    else if (B <= 4) k_hc_up_pre_gated_sudot4<4><<<grid, 128, 0, stream>>>((const block_q8_0*)w_up_q8, xq, xn, mixed, n_embd, hc, B);
    else             k_hc_up_pre_gated_sudot4<8><<<grid, 128, 0, stream>>>((const block_q8_0*)w_up_q8, xq, xn, mixed, n_embd, hc, B);
}

// ============================================================================
// High-Occupancy Fused HC Mix Pipeline (Q8_0 & Q6_K, Interleaved w_up, LDS lo_q)
// ============================================================================

// Fused HC RMSNorm + Q8_1 quantization (eliminates standalone k_quant_q8_1 launch!)
__global__ void k_hc_norm_q8_1(const float* __restrict__ res_hc, const float* __restrict__ gamma,
                               float* __restrict__ xn, block_q8_1* __restrict__ xn_q,
                               int n_embd, int hc, float eps) {
    int sc = blockIdx.x;
    int c  = sc % hc;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb_embd = n_embd >> 5; // 64

    const float* x = res_hc + (size_t)sc * n_embd;
    const float* g = gamma  + (size_t)c * n_embd;
    float* out     = xn     + (size_t)sc * n_embd;
    block_q8_1* xq = xn_q   + (size_t)sc * nb_embd;

    float r[8];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int blk = it * 8 + warp;
        int i = blk * 32 + lane;
        float v = (i < n_embd) ? x[i] : 0.0f;
        r[it] = v;
        ss += v * v;
    }
    __shared__ float smem[8];
    ss = warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3]
                  + smem[4] + smem[5] + smem[6] + smem[7];
        smem[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = smem[0];

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int blk = it * 8 + warp;
        if (blk < nb_embd) {
            int i = blk * 32 + lane;
            float v = r[it] * inv * g[i];
            out[i] = v;
            float amax = warp_max(fabsf(v));
            float d  = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            xq[blk].qs[lane] = (int8_t)q;
            if (lane == 0) {
                xq[blk].d = d;
                xq[blk].s = 0.0f;
            }
        }
    }
}

// High-occupancy Split-K Q6_K down_inject ([260 x 8192]) + scale(1/4) + SiLU + split (260 blocks x 128 threads!)
template <int MAX_B>
__global__ void k_hc_down_inject_q6k_splitk(
    const block_q6_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y_lo,
    float* __restrict__ Y_inj,
    int M, int K, int B, int hc_lr, int hc) {
    int row = blockIdx.x;
    if (row >= M) return;
    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31;

    const int nb_k = K >> 8; // 32
    const int nb32 = K >> 5; // 256
    const int n   = lane >> 4;
    const int q32 = (lane >> 3) & 1;
    const int l   = (lane & 7) * 4;
    const int is  = l >> 4;
    const block_q6_K* wrow = W + (size_t)row * nb_k;

    float acc[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) acc[t] = 0.0f;

    for (int b = warp; b < nb_k; b += 4) {
        const block_q6_K* blk = wrow + b;
        float d = d_fp16_to_fp32(blk->d);
        const uint8_t* ql = blk->ql + n * 64 + q32 * 32;
        const uint8_t* qh = blk->qh + n * 32;
        const int8_t*  sc = blk->scales + n * 8;
        uint32_t qlv, qhv;
        memcpy(&qlv, ql + l, 4);
        memcpy(&qhv, qh + l, 4);
        uint32_t u_a = (qlv & 0x0F0F0F0Fu) | (((qhv >> (q32 * 2))     & 0x03030303u) << 4);
        uint32_t u_b = ((qlv >> 4) & 0x0F0F0F0Fu) | (((qhv >> (q32 * 2 + 4)) & 0x03030303u) << 4);
        int32_t w_a = (int32_t)((u_a & 0x1F1F1F1Fu) | (((~u_a) & 0x20202020u) * 7u));
        int32_t w_b = (int32_t)((u_b & 0x1F1F1F1Fu) | (((~u_b) & 0x20202020u) * 7u));
        float sa = d * (float)sc[is + q32 * 2];
        float sb = d * (float)sc[is + q32 * 2 + 4];
        int blk_a = b * 8 + n * 4 + q32;
        int blk_b = blk_a + 2;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xa = X + (size_t)t * nb32 + blk_a;
                const block_q8_1* xb = X + (size_t)t * nb32 + blk_b;
                int32_t xv_a, xv_b;
                memcpy(&xv_a, xa->qs + l, 4);
                memcpy(&xv_b, xb->qs + l, 4);
                int32_t dpa = d_sdot4(w_a, xv_a, 0);
                int32_t dpb = d_sdot4(w_b, xv_b, 0);
                acc[t] = fmaf(sa * xa->d, (float)dpa,
                              fmaf(sb * xb->d, (float)dpb, acc[t]));
            }
        }
    }

    __shared__ float smem[4][MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float ws = warp_sum(acc[t]);
            if (lane == 0) smem[warp][t] = ws;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < B) {
        float val = (smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]) * (1.0f / (float)hc);
        if (row < hc_lr) Y_lo[(size_t)lane * hc_lr + row] = d_silu(val);
        else             Y_inj[(size_t)lane * hc + (row - hc_lr)] = val;
    }
}

// High-occupancy HC up_pre_gated with LDS-quantized lo (zero extra k_quant_q8_1 launch!)
// 256 blocks x 256 threads (8 warps/block = 1 warp per output dim d, 2048 warps total!)
// When INTERLEAVED == true, w_up has layout [n_embd, hc, 1 block_q6_K / 8 block_q8_0] -> 100% coalesced!
template <int WTYPE, int MAX_B, bool INTERLEAVED>
__global__ void k_hc_up_pre_gated_lds(
    const void*  __restrict__ w_up,
    const float* __restrict__ d_lo,
    const float* __restrict__ d_xn,
    float*       __restrict__ mixed_out,
    int n_embd, int hc, int B) {
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int d    = blockIdx.x * 8 + warp;

    // All 8 warps cooperatively quantize d_lo[0..B-1, 0..255] into LDS (1 warp per 32-elem block!)
    __shared__ block_q8_1 s_lo_q[MAX_B][8];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float v = d_lo[(size_t)t * 256 + warp * 32 + lane];
            float amax = warp_max(fabsf(v));
            float sc = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            s_lo_q[t][warp].qs[lane] = (int8_t)q;
            if (lane == 0) s_lo_q[t][warp].d = sc;
        }
    }
    __syncthreads();
    if (d >= n_embd) return;

    float out_sum[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) out_sum[t] = 0.0f;

    if constexpr (WTYPE == (int)GGMLType::Q6_K) {
        const block_q6_K* wup = reinterpret_cast<const block_q6_K*>(w_up);
        const int n     = lane >> 4;
        const int q32   = (lane >> 3) & 1;
        const int l     = (lane & 7) * 4;
        const int is    = l >> 4;
        const int blk_a = n * 4 + q32;
        const int blk_b = blk_a + 2;
        int32_t xv_a[MAX_B], xv_b[MAX_B];
        float   xd_a[MAX_B], xd_b[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xa = &s_lo_q[t][blk_a];
                const block_q8_1* xb = &s_lo_q[t][blk_b];
                xd_a[t] = xa->d;
                xd_b[t] = xb->d;
                memcpy(&xv_a[t], xa->qs + l, 4);
                memcpy(&xv_b[t], xb->qs + l, 4);
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int row = INTERLEAVED ? (d * 4 + c) : (c * n_embd + d);
            const block_q6_K* blk = wup + row;
            float dw = d_fp16_to_fp32(blk->d);
            const uint8_t* ql = blk->ql + n * 64 + q32 * 32;
            const uint8_t* qh = blk->qh + n * 32;
            const int8_t*  sc = blk->scales + n * 8;
            uint32_t qlv, qhv;
            memcpy(&qlv, ql + l, 4);
            memcpy(&qhv, qh + l, 4);
            uint32_t u_a = (qlv & 0x0F0F0F0Fu) | (((qhv >> (q32 * 2))     & 0x03030303u) << 4);
            uint32_t u_b = ((qlv >> 4) & 0x0F0F0F0Fu) | (((qhv >> (q32 * 2 + 4)) & 0x03030303u) << 4);
            int32_t w_a = (int32_t)((u_a & 0x1F1F1F1Fu) | (((~u_a) & 0x20202020u) * 7u));
            int32_t w_b = (int32_t)((u_b & 0x1F1F1F1Fu) | (((~u_b) & 0x20202020u) * 7u));
            float sa = dw * (float)sc[is + q32 * 2];
            float sb = dw * (float)sc[is + q32 * 2 + 4];
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    int32_t dpa = d_sdot4(w_a, xv_a[t], 0);
                    int32_t dpb = d_sdot4(w_b, xv_b[t], 0);
                    float g = warp_sum(fmaf(sa * xd_a[t], (float)dpa, sb * xd_b[t] * (float)dpb));
                    if (lane == 0) {
                        out_sum[t] += d_xn[((size_t)t * hc + c) * n_embd + d] * d_sigmoid(g);
                    }
                }
            }
        }
    } else {
        const block_q8_0* wup = reinterpret_cast<const block_q8_0*>(w_up);
        const int blk = lane >> 2;
        const int e0  = (lane & 3) * 8;
        int32_t x0[MAX_B], x1[MAX_B];
        float   xd[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xb = &s_lo_q[t][blk];
                xd[t] = xb->d;
                memcpy(&x0[t], xb->qs + e0, 4);
                memcpy(&x1[t], xb->qs + e0 + 4, 4);
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int row = INTERLEAVED ? (d * 4 + c) : (c * n_embd + d);
            const block_q8_0* wb = wup + (size_t)row * 8 + blk;
            float wd = d_fp16_to_fp32(wb->d);
            int32_t w0, w1;
            memcpy(&w0, wb->qs + e0, 4);
            memcpy(&w1, wb->qs + e0 + 4, 4);
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    int32_t dp = d_sdot4(w0, x0[t], 0);
                    dp = d_sdot4(w1, x1[t], dp);
                    float g = warp_sum(wd * xd[t] * (float)dp);
                    if (lane == 0) {
                        out_sum[t] += d_xn[((size_t)t * hc + c) * n_embd + d] * d_sigmoid(g);
                    }
                }
            }
        }
    }

    if (lane == 0) {
        const float inv_hc = 1.0f / (float)hc;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) mixed_out[(size_t)t * n_embd + d] = out_sum[t] * inv_hc;
        }
    }
}

static uint32_t* g_hc_bar_buf = nullptr;

static inline uint32_t* ensure_hc_bar_buf() {
    if (!g_hc_bar_buf) {
        HIP_CHECK(hipMalloc(&g_hc_bar_buf, 2 * sizeof(uint32_t)));
        HIP_CHECK(hipMemset(g_hc_bar_buf, 0, 2 * sizeof(uint32_t)));
    }
    return g_hc_bar_buf;
}

__device__ __forceinline__ void hc_grid_barrier(uint32_t* bar, int nblk) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        uint32_t gen = __hip_atomic_load(&bar[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        uint32_t old = __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old + 1u == (uint32_t)nblk) {
            __hip_atomic_store(&bar[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&bar[1], gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&bar[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
}

// 1-launch fused 128-bit Q6_K down_inject ([260 x 8192]) + barrier + 4-channel-parallel interleaved up_pre_gated ([2048 x 4 x 256])!
// Launched with grid = 260 blocks x 128 threads (8 lanes/super-block in BOTH Step A & Step B!)
template <int MAX_B>
__global__ void k_hc_down_up_1launch_q6k(
    const block_q6_K* __restrict__ w_di,
    const block_q6_K* __restrict__ w_up_int,
    const block_q8_1* __restrict__ xq,
    const float*      __restrict__ d_xn,
    float*            __restrict__ d_lo,
    float*            __restrict__ mixed_out,
    float*            __restrict__ inject_out,
    uint32_t*         __restrict__ bar,
    int n_embd, int B) {
    const int warp     = threadIdx.x >> 5; // 0..3
    const int lane     = threadIdx.x & 31;
    const int blk_lane = lane >> 3;        // 0..3 (4 super-blocks/warp in Step A; 4 channels in Step B!)
    const int sub      = lane & 7;         // 0..7 (8 lanes/super-block, 128-bit uint4!)
    const int n        = sub >> 2;         // 0..1
    const int q32      = (sub >> 1) & 1;   // 0..1
    const int is       = sub & 1;          // 0..1 (16-elem half)

    auto unpack6 = [&](uint32_t ql, uint32_t qh, int32_t& wa, int32_t& wb) {
        uint32_t ua = (ql & 0x0F0F0F0Fu) | (((qh >> (q32 * 2)) & 0x03030303u) << 4);
        uint32_t ub = ((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> (q32 * 2 + 4)) & 0x03030303u) << 4);
        wa = (int32_t)((ua & 0x1F1F1F1Fu) | (((~ua) & 0x20202020u) * 7u));
        wb = (int32_t)((ub & 0x1F1F1F1Fu) | (((~ub) & 0x20202020u) * 7u));
    };

    __shared__ float smem[4][MAX_B];

    // Step A: down_inject (row = blockIdx.x, 0..259, 32 super-blocks across 4 warps = ONLY 2 iters!)
    const int row = blockIdx.x;
    const block_q6_K* wrow = w_di + (size_t)row * 32;
    float acc[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) acc[t] = 0.0f;

    #pragma unroll
    for (int b = warp * 4 + blk_lane; b < 32; b += 16) {
        const block_q6_K* blk = wrow + b;
        float d = d_fp16_to_fp32(blk->d);
        uint4 qlv, qhv;
        memcpy(&qlv, blk->ql + n * 64 + q32 * 32 + is * 16, 16);
        memcpy(&qhv, blk->qh + n * 32 + is * 16, 16);
        const int8_t* sc = blk->scales + n * 8;
        float sa = d * (float)sc[is + q32 * 2];
        float sb = d * (float)sc[is + q32 * 2 + 4];
        int32_t wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3;
        unpack6(qlv.x, qhv.x, wa0, wb0);
        unpack6(qlv.y, qhv.y, wa1, wb1);
        unpack6(qlv.z, qhv.z, wa2, wb2);
        unpack6(qlv.w, qhv.w, wa3, wb3);
        int blk_a = b * 8 + n * 4 + q32;
        int blk_b = blk_a + 2;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xa = xq + (size_t)t * 256 + blk_a;
                const block_q8_1* xb = xq + (size_t)t * 256 + blk_b;
                uint4 xva, xvb;
                memcpy(&xva, xa->qs + is * 16, 16);
                memcpy(&xvb, xb->qs + is * 16, 16);
                int32_t dpa = d_sdot4(wa0, (int32_t)xva.x, 0);
                dpa = d_sdot4(wa1, (int32_t)xva.y, dpa);
                dpa = d_sdot4(wa2, (int32_t)xva.z, dpa);
                dpa = d_sdot4(wa3, (int32_t)xva.w, dpa);
                int32_t dpb = d_sdot4(wb0, (int32_t)xvb.x, 0);
                dpb = d_sdot4(wb1, (int32_t)xvb.y, dpb);
                dpb = d_sdot4(wb2, (int32_t)xvb.z, dpb);
                dpb = d_sdot4(wb3, (int32_t)xvb.w, dpb);
                acc[t] = fmaf(sa * xa->d, (float)dpa,
                              fmaf(sb * xb->d, (float)dpb, acc[t]));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float ws = warp_sum(acc[t]);
            if (lane == 0) smem[warp][t] = ws;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < B) {
        float val = (smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]) * 0.25f;
        if (row < 256) {
            float sv = d_silu(val);
            __hip_atomic_store(&d_lo[(size_t)lane * 256 + row], sv, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            inject_out[(size_t)lane * 4 + (row - 256)] = val;
        }
    }

    hc_grid_barrier(bar, gridDim.x);

    // Step B: Cooperatively quantize d_lo[0..B-1, 0..255] into LDS + 4-channel-parallel up_pre_gated!
    __shared__ block_q8_1 s_lo_q[MAX_B][8];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int blk = warp * 2 + k;
                float v = __hip_atomic_load(&d_lo[(size_t)t * 256 + blk * 32 + lane], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                float amax = warp_max(fabsf(v));
                float sc = amax * (1.0f / 127.0f);
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                s_lo_q[t][blk].qs[lane] = (int8_t)q;
                if (lane == 0) s_lo_q[t][blk].d = sc;
            }
        }
    }
    __syncthreads();

    const int c     = blk_lane; // 0..3 (ALL 4 channels in parallel within 1 warp!)
    const int blk_a = n * 4 + q32;
    const int blk_b = blk_a + 2;
    const int stride = gridDim.x * 4; // 1040 warps -> 2 dims per warp
    for (int d = blockIdx.x * 4 + warp; d < n_embd; d += stride) {
        const block_q6_K* blk = w_up_int + (size_t)d * 4 + c;
        float dw = d_fp16_to_fp32(blk->d);
        uint4 qlv, qhv;
        memcpy(&qlv, blk->ql + n * 64 + q32 * 32 + is * 16, 16);
        memcpy(&qhv, blk->qh + n * 32 + is * 16, 16);
        const int8_t* sc = blk->scales + n * 8;
        float sa = dw * (float)sc[is + q32 * 2];
        float sb = dw * (float)sc[is + q32 * 2 + 4];
        int32_t wa0, wb0, wa1, wb1, wa2, wb2, wa3, wb3;
        unpack6(qlv.x, qhv.x, wa0, wb0);
        unpack6(qlv.y, qhv.y, wa1, wb1);
        unpack6(qlv.z, qhv.z, wa2, wb2);
        unpack6(qlv.w, qhv.w, wa3, wb3);
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xa = &s_lo_q[t][blk_a];
                const block_q8_1* xb = &s_lo_q[t][blk_b];
                uint4 xva, xvb;
                memcpy(&xva, xa->qs + is * 16, 16);
                memcpy(&xvb, xb->qs + is * 16, 16);
                int32_t dpa = d_sdot4(wa0, (int32_t)xva.x, 0);
                dpa = d_sdot4(wa1, (int32_t)xva.y, dpa);
                dpa = d_sdot4(wa2, (int32_t)xva.z, dpa);
                dpa = d_sdot4(wa3, (int32_t)xva.w, dpa);
                int32_t dpb = d_sdot4(wb0, (int32_t)xvb.x, 0);
                dpb = d_sdot4(wb1, (int32_t)xvb.y, dpb);
                dpb = d_sdot4(wb2, (int32_t)xvb.z, dpb);
                dpb = d_sdot4(wb3, (int32_t)xvb.w, dpb);
                float g = fmaf(sa * xa->d, (float)dpa, sb * xb->d * (float)dpb);
                // 8-lane subgroup sum for channel c
                g += __shfl_xor(g, 4, 32);
                g += __shfl_xor(g, 2, 32);
                g += __shfl_xor(g, 1, 32);
                // Lanes 0, 8, 16, 24 each compute their channel's gated xn, then 2-step sum into lane 0!
                float contrib = (sub == 0) ? (d_xn[((size_t)t * 4 + c) * n_embd + d] * d_sigmoid(g)) : 0.0f;
                contrib += __shfl_xor(contrib, 8, 32);
                contrib += __shfl_xor(contrib, 16, 32);
                if (lane == 0) mixed_out[(size_t)t * n_embd + d] = contrib * 0.25f;
            }
        }
    }
}

static bool can_use_hc_1launch(int B) {
    static int cap1 = -1, cap4 = -1, cap8 = -1;
    if (cap1 < 0) {
        int dev = 0, cus = 0;
        if (hipGetDevice(&dev) == hipSuccess &&
            hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess) {
            int mb1 = 0, mb4 = 0, mb8 = 0;
            (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&mb1, k_hc_down_up_1launch_q6k<1>, 128, 0);
            (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&mb4, k_hc_down_up_1launch_q6k<4>, 128, 0);
            (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&mb8, k_hc_down_up_1launch_q6k<8>, 128, 0);
            cap1 = mb1 * cus;
            cap4 = mb4 * cus;
            cap8 = mb8 * cus;
        } else {
            cap1 = cap4 = cap8 = 0;
        }
    }
    if (B == 1) return cap1 >= 260;
    if (B <= 4) return cap4 >= 260;
    return cap8 >= 260;
}

void hip_hc_mix_fast(hipStream_t stream,
                     const float* res_hc, const float* w_norm,
                     const void* w_di, GGMLType di_type,
                     const void* w_up, GGMLType up_type, bool w_up_interleaved,
                     float* d_xn, float* d_lo, float* mixed_out, float* inject_out,
                     int n_embd, int hc, int hc_lr, int B, float eps,
                     bool xn_pre_normed) {
    int hc_dim = hc * n_embd;
    block_q8_1* xq = ensure_q8_1_buf((size_t)B * (hc_dim / 32));
    if (!xn_pre_normed) {
        k_hc_norm_q8_1<<<B * hc, 256, 0, stream>>>(res_hc, w_norm, d_xn, xq, n_embd, hc, eps);
    }
    if (di_type == GGMLType::Q6_K && up_type == GGMLType::Q6_K && w_up_interleaved &&
        hc == 4 && hc_lr == 256 && n_embd == 2048 && can_use_hc_1launch(B)) {
        uint32_t* bar = ensure_hc_bar_buf();
        if (B == 1)      k_hc_down_up_1launch_q6k<1><<<260, 128, 0, stream>>>((const block_q6_K*)w_di, (const block_q6_K*)w_up, xq, d_xn, d_lo, mixed_out, inject_out, bar, n_embd, 1);
        else if (B <= 4) k_hc_down_up_1launch_q6k<4><<<260, 128, 0, stream>>>((const block_q6_K*)w_di, (const block_q6_K*)w_up, xq, d_xn, d_lo, mixed_out, inject_out, bar, n_embd, B);
        else             k_hc_down_up_1launch_q6k<8><<<260, 128, 0, stream>>>((const block_q6_K*)w_di, (const block_q6_K*)w_up, xq, d_xn, d_lo, mixed_out, inject_out, bar, n_embd, B);
        return;
    }
    int M_di = hc_lr + hc;
    if (di_type == GGMLType::Q6_K) {
        if (B == 1)      k_hc_down_inject_q6k_splitk<1><<<M_di, 128, 0, stream>>>((const block_q6_K*)w_di, xq, d_lo, inject_out, M_di, hc_dim, 1, hc_lr, hc);
        else if (B <= 4) k_hc_down_inject_q6k_splitk<4><<<M_di, 128, 0, stream>>>((const block_q6_K*)w_di, xq, d_lo, inject_out, M_di, hc_dim, B, hc_lr, hc);
        else             k_hc_down_inject_q6k_splitk<8><<<M_di, 128, 0, stream>>>((const block_q6_K*)w_di, xq, d_lo, inject_out, M_di, hc_dim, B, hc_lr, hc);
    } else {
        if (B == 1)      k_gemv_q8_sudot4_splitk<1, true><<<M_di, 128, 0, stream>>>((const block_q8_0*)w_di, xq, d_lo, inject_out, M_di, hc_dim, 1, hc_lr, hc);
        else if (B <= 4) k_gemv_q8_sudot4_splitk<4, true><<<M_di, 128, 0, stream>>>((const block_q8_0*)w_di, xq, d_lo, inject_out, M_di, hc_dim, B, hc_lr, hc);
        else             k_gemv_q8_sudot4_splitk<8, true><<<M_di, 128, 0, stream>>>((const block_q8_0*)w_di, xq, d_lo, inject_out, M_di, hc_dim, B, hc_lr, hc);
    }
    int g_up = (n_embd + 7) / 8;
    if (up_type == GGMLType::Q6_K) {
        if (w_up_interleaved) {
            if (B == 1)      k_hc_up_pre_gated_lds<(int)GGMLType::Q6_K, 1, true><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, 1);
            else if (B <= 4) k_hc_up_pre_gated_lds<(int)GGMLType::Q6_K, 4, true><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, B);
            else             k_hc_up_pre_gated_lds<(int)GGMLType::Q6_K, 8, true><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, B);
        } else {
            if (B == 1)      k_hc_up_pre_gated_lds<(int)GGMLType::Q6_K, 1, false><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, 1);
            else if (B <= 4) k_hc_up_pre_gated_lds<(int)GGMLType::Q6_K, 4, false><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, B);
            else             k_hc_up_pre_gated_lds<(int)GGMLType::Q6_K, 8, false><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, B);
        }
    } else {
        if (w_up_interleaved) {
            if (B == 1)      k_hc_up_pre_gated_lds<(int)GGMLType::Q8_0, 1, true><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, 1);
            else if (B <= 4) k_hc_up_pre_gated_lds<(int)GGMLType::Q8_0, 4, true><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, B);
            else             k_hc_up_pre_gated_lds<(int)GGMLType::Q8_0, 8, true><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, B);
        } else {
            if (B == 1)      k_hc_up_pre_gated_lds<(int)GGMLType::Q8_0, 1, false><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, 1);
            else if (B <= 4) k_hc_up_pre_gated_lds<(int)GGMLType::Q8_0, 4, false><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, B);
            else             k_hc_up_pre_gated_lds<(int)GGMLType::Q8_0, 8, false><<<g_up, 256, 0, stream>>>(w_up, d_lo, d_xn, mixed_out, n_embd, hc, B);
        }
    }
}

// Single-block lightweight wait kernel with skip_step fast-path when n_cpu_tasks == 0!
__global__ void k_mailbox_wait(HybridMailbox* mb, uint32_t step, const DynamicStepParams* d_dyn, uint32_t layer_off) {
    if (threadIdx.x == 0) {
        uint32_t target = d_dyn ? (d_dyn->step_base + layer_off) : step;
        if (mb->skip_step == target) return;
        while (mb->cpu_done < target) {
            __threadfence_system();
        }
        __threadfence_system();
    }
}

__global__ void k_hc_combine(float* __restrict__ res_hc,
                             const float* __restrict__ block_out,
                             const float* __restrict__ extra_add,
                             HybridMailbox* __restrict__ mb,
                             const uint32_t* __restrict__ gpu_skip_step,
                             uint32_t wait_step, const DynamicStepParams* d_dyn, uint32_t layer_off,
                             const float* __restrict__ inject,
                             int n_embd, int hc, int B) {
    __shared__ int s_has_cpu;
    if (threadIdx.x == 0) {
        int has = 0;
        if (mb) {
            uint32_t target = d_dyn ? (d_dyn->step_base + layer_off) : wait_step;
            uint32_t skipped = gpu_skip_step
                ? *gpu_skip_step
                : __hip_atomic_load(const_cast<uint32_t*>(&mb->skip_step), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (skipped != target) {
                while (__hip_atomic_load(const_cast<uint32_t*>(&mb->cpu_done), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
                    __builtin_amdgcn_s_sleep(2);
                }
                has = 1;
            }
        }
        s_has_cpu = has;
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * n_embd) return;
    int b = idx / n_embd;
    int d = idx % n_embd;
    float val = block_out[idx];
    if (extra_add) val += extra_add[idx];
    if (s_has_cpu) val += mb->cpu_out[idx];

    float* rb = res_hc + (size_t)b * hc * n_embd + d;
    const float* inj = inject + b * hc;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            rb[c * n_embd] += (2.0f * d_sigmoid(inj[c])) * val;
        }
    }
}

// Fused mailbox wait + HC combine + next HC RMSNorm + Q8_1 quantization (eliminates 40 k_mailbox_wait + 78 k_hc_norm launches!)
__global__ void k_hc_combine_and_norm_q8_1(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ extra_add,
    HybridMailbox* __restrict__ mb,
    const uint32_t* __restrict__ gpu_skip_step,
    uint32_t wait_step, const DynamicStepParams* d_dyn, uint32_t layer_off,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    float* __restrict__ d_xn,
    block_q8_1* __restrict__ d_xn_q,
    int n_embd, int hc, float eps) {
    __shared__ int s_has_cpu;
    if (threadIdx.x == 0) {
        int has = 0;
        if (mb) {
            uint32_t target = d_dyn ? (d_dyn->step_base + layer_off) : wait_step;
            uint32_t skipped = gpu_skip_step
                ? *gpu_skip_step
                : __hip_atomic_load(const_cast<uint32_t*>(&mb->skip_step), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (skipped != target) {
                while (__hip_atomic_load(const_cast<uint32_t*>(&mb->cpu_done), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
                    __builtin_amdgcn_s_sleep(2);
                }
                has = 1;
            }
        }
        s_has_cpu = has;
    }
    __syncthreads();

    int sc   = blockIdx.x;
    int b    = sc / hc;
    int c    = sc % hc;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb_embd = n_embd >> 5;

    float* rb = res_hc + (size_t)sc * n_embd;
    const float* bo = block_out + (size_t)b * n_embd;
    const float* ea = extra_add ? (extra_add + (size_t)b * n_embd) : nullptr;
    const float* co = s_has_cpu ? (mb->cpu_out + (size_t)b * n_embd) : nullptr;
    const float inj_scale = 2.0f * d_sigmoid(inject[(size_t)b * hc + c]);
    const float* g = next_gamma + (size_t)c * n_embd;
    float* out     = d_xn       + (size_t)sc * n_embd;
    block_q8_1* xq = d_xn_q     + (size_t)sc * nb_embd;

    float r[8];
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int blk = it * 8 + warp;
        int i = blk * 32 + lane;
        float val = bo[i];
        if (ea) val += ea[i];
        if (co) val += co[i];
        float rv = fmaf(inj_scale, val, rb[i]);
        rb[i] = rv;
        r[it] = rv;
        ss += rv * rv;
    }

    __shared__ float smem[8];
    ss = warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3]
                  + smem[4] + smem[5] + smem[6] + smem[7];
        smem[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = smem[0];

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int blk = it * 8 + warp;
        int i = blk * 32 + lane;
        float v = r[it] * inv * g[i];
        out[i] = v;
        float amax = warp_max(fabsf(v));
        float d  = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        xq[blk].qs[lane] = (int8_t)q;
        if (lane == 0) {
            xq[blk].d = d;
            xq[blk].s = 0.0f;
        }
    }
}

void hip_hc_combine(hipStream_t stream, float* res_hc, const float* block_out, const float* extra_add,
                    const float* inject, HybridMailbox* wait_mailbox, uint32_t wait_step,
                    const DynamicStepParams* d_dyn, uint32_t layer_off,
                    int n_embd, int hc, int B,
                    const float* next_norm_w, float* d_xn_out, float eps,
                    const uint32_t* gpu_skip_step) {
    if (next_norm_w != nullptr && d_xn_out != nullptr && B <= 8 && n_embd == 2048) {
        block_q8_1* xq = ensure_q8_1_buf((size_t)B * (hc * n_embd / 32));
        k_hc_combine_and_norm_q8_1<<<B * hc, 256, 0, stream>>>(
            res_hc, block_out, extra_add, wait_mailbox, gpu_skip_step, wait_step, d_dyn, layer_off,
            inject, next_norm_w, d_xn_out, xq, n_embd, hc, eps);
        return;
    }
    int total = B * n_embd;
    k_hc_combine<<<(total + 255) / 256, 256, 0, stream>>>(
        res_hc, block_out, extra_add, wait_mailbox, gpu_skip_step, wait_step, d_dyn, layer_off, inject, n_embd, hc, B);
}

// ============================================================================
// PLE (Per-Layer Token Embedding) Kernel (blk.1)
// ============================================================================

__global__ void k_ple_stage1_gate_and_norm(
    const float* __restrict__ res_hc,    // [B, 8192]
    const float* __restrict__ ple_key,   // [B, 8192]
    const float* __restrict__ ple_value, // [B, 2048]
    const float* __restrict__ norm_key,  // [8192]
    const float* __restrict__ norm_query,// [8192]
    const float* __restrict__ norm_conv, // [8192]
    float* __restrict__ gated_out,       // [B, 8192]
    float* __restrict__ norm_conv_out,   // [B, 8192]
    int n_embd, int hc, float eps) {
    // 1 block (256 threads) per (token b, stream c)
    int sc = blockIdx.x;
    int b  = sc / hc;
    int c  = sc % hc;
    int off = (b * hc + c) * n_embd;
    const float* k_in = ple_key + off;
    const float* q_in = res_hc  + off;
    const float* nk   = norm_key   + c * n_embd;
    const float* nq   = norm_query + c * n_embd;
    const float* nc   = norm_conv  + c * n_embd;
    const float* val  = ple_value  + b * n_embd;

    __shared__ float smem[16];
    float ss_k = 0.0f, ss_q = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        ss_k += k_in[i] * k_in[i];
        ss_q += q_in[i] * q_in[i];
    }
    ss_k = warp_sum(ss_k);
    ss_q = warp_sum(ss_q);
    if ((threadIdx.x & 31) == 0) {
        smem[threadIdx.x >> 5] = ss_k;
        smem[8 + (threadIdx.x >> 5)] = ss_q;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int w = 0; w < 8; ++w) { tk += smem[w]; tq += smem[8 + w]; }
        smem[0] = rsqrtf(tk / (float)n_embd + eps);
        smem[1] = rsqrtf(tq / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_k = smem[0], inv_q = smem[1];

    // Dot product of normed key and normed query
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float kn = k_in[i] * inv_k * nk[i];
        float qn = q_in[i] * inv_q * nq[i];
        dot += kn * qn;
    }
    dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = dot;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += smem[w];
        s *= rsqrtf((float)n_embd);
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        smem[0] = d_sigmoid(sgn * mag);
    }
    __syncthreads();
    float gate = smem[0];

    // gated = value * gate, then RMSNorm with norm_conv
    float ss_g = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float g = val[i] * gate;
        gated_out[off + i] = g;
        ss_g += g * g;
    }
    ss_g = warp_sum(ss_g);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss_g;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tg = 0.0f;
        for (int w = 0; w < 8; ++w) tg += smem[w];
        smem[0] = rsqrtf(tg / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_g = smem[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        norm_conv_out[off + i] = gated_out[off + i] * inv_g * nc[i];
    }
}

__global__ void k_ple_stage2_conv_add(
    float* __restrict__ res_hc,            // [B, 8192]
    const float* __restrict__ gated,       // [B, 8192]
    const float* __restrict__ normed,      // [B, 8192]
    const void* __restrict__ conv_w,       // [8192, 4] F16 / BF16 / F32
    uint32_t conv_w_type,
    float* __restrict__ conv_hist,         // [9, 8192] F32
    float* __restrict__ conv_hist_snap,    // optional [B, 9, 8192]
    int hc_dim, int B) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;

    float w0, w1, w2, w3;
    if (conv_w_type == (uint32_t)GGMLType::BF16) {
        const uint16_t* cw = reinterpret_cast<const uint16_t*>(conv_w);
        w0 = d_bf16_to_fp32(cw[ch * 4 + 0]);
        w1 = d_bf16_to_fp32(cw[ch * 4 + 1]);
        w2 = d_bf16_to_fp32(cw[ch * 4 + 2]);
        w3 = d_bf16_to_fp32(cw[ch * 4 + 3]);
    } else if (conv_w_type == (uint32_t)GGMLType::F32) {
        const float* cw = reinterpret_cast<const float*>(conv_w);
        w0 = cw[ch * 4 + 0]; w1 = cw[ch * 4 + 1]; w2 = cw[ch * 4 + 2]; w3 = cw[ch * 4 + 3];
    } else {
        const uint16_t* cw = reinterpret_cast<const uint16_t*>(conv_w);
        w0 = d_fp16_to_fp32(cw[ch * 4 + 0]);
        w1 = d_fp16_to_fp32(cw[ch * 4 + 1]);
        w2 = d_fp16_to_fp32(cw[ch * 4 + 2]);
        w3 = d_fp16_to_fp32(cw[ch * 4 + 3]);
    }

    // Load 9 history elements for this channel into registers
    float h[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) h[k] = conv_hist[k * hc_dim + ch];

    for (int b = 0; b < B; ++b) {
        float cur = normed[b * hc_dim + ch];
        // Taps: k=0 -> h[0] (t-9), k=1 -> h[3] (t-6), k=2 -> h[6] (t-3), k=3 -> cur (t)
        float csum = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        float cout = d_silu(csum);
        res_hc[b * hc_dim + ch] += gated[b * hc_dim + ch] + cout;

        // Shift history left by 1
        #pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = h[k + 1];
        h[8] = cur;

        if (conv_hist_snap && b < B - 1) {
            float* snap = conv_hist_snap + (size_t)b * 9 * hc_dim;
            #pragma unroll
            for (int k = 0; k < 9; ++k) snap[k * hc_dim + ch] = h[k];
        }
    }

    // Write back final history
    #pragma unroll
    for (int k = 0; k < 9; ++k) conv_hist[k * hc_dim + ch] = h[k];
}

// Temp buffers for PLE are reused via caller scratch? Actually let's allocate tiny static/passed buffers?
// Wait: we can do PLE stage1 in-place on scratch! Let's allocate persistent scratch inside hip_ple_apply on first call or use a small device buffer.
static float* g_ple_gated_buf = nullptr;
static float* g_ple_norm_buf  = nullptr;
static int    g_ple_buf_cap   = 0;

void hip_ple_apply(
    hipStream_t stream,
    float* res_hc,
    const float* ple_key,
    const float* ple_value,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const void* conv_w,
    GGMLType conv_w_type,
    float* conv_hist,
    float* conv_hist_snap,
    int n_embd, int hc, int B, float eps) {
    int hc_dim = n_embd * hc;
    if (B > g_ple_buf_cap) {
        if (g_ple_gated_buf) HIP_CHECK(hipFree(g_ple_gated_buf));
        if (g_ple_norm_buf)  HIP_CHECK(hipFree(g_ple_norm_buf));
        g_ple_buf_cap = std::max(B, 512);
        HIP_CHECK(hipMalloc(&g_ple_gated_buf, (size_t)g_ple_buf_cap * hc_dim * sizeof(float)));
        HIP_CHECK(hipMalloc(&g_ple_norm_buf,  (size_t)g_ple_buf_cap * hc_dim * sizeof(float)));
    }
    k_ple_stage1_gate_and_norm<<<B * hc, 256, 0, stream>>>(
        res_hc, ple_key, ple_value, norm_key, norm_query, norm_conv,
        g_ple_gated_buf, g_ple_norm_buf, n_embd, hc, eps);
    k_ple_stage2_conv_add<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
        res_hc, g_ple_gated_buf, g_ple_norm_buf, conv_w, (uint32_t)conv_w_type, conv_hist, conv_hist_snap, hc_dim, B);
}

// ============================================================================
// SSM / Gated DeltaNet Kernels (31 recurrent layers)
// ============================================================================

// Fused 1-launch SSM conv1d + SiLU + Q/K L2-norm + beta/gate (eliminates k_ssm_l2norm_and_ba = 30 launches/tok!)
__global__ void k_ssm_conv_l2norm_ba(
    const float* __restrict__ qkvz,       // [B, 12288]
    const float* __restrict__ ba,         // [B, 64]
    const float* __restrict__ conv_w,     // [8192, 4]
    const float* __restrict__ dt_bias,    // [32]
    const float* __restrict__ ssm_a,      // [32]
    float* __restrict__ conv_state,       // [3, 8192]
    float* __restrict__ conv_state_snap,  // optional [B, 3, 8192]
    float* __restrict__ q_out,            // [B, 2048]
    float* __restrict__ k_out,            // [B, 2048]
    float* __restrict__ v_out,            // [B, 4096]
    float* __restrict__ g_out,            // [B, 32]
    float* __restrict__ beta_out,         // [B, 32]
    int B, float eps) {
    // 64 blocks x 128 threads: blocks 0..15 = Q heads, 16..31 = K heads, 32..63 = V heads
    const int head = blockIdx.x;
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int ch   = head * 128 + tid;
    const bool is_qk = (head < 32);

    float w0 = conv_w[ch * 4 + 0];
    float w1 = conv_w[ch * 4 + 1];
    float w2 = conv_w[ch * 4 + 2];
    float w3 = conv_w[ch * 4 + 3];

    float h0 = conv_state[0 * 8192 + ch];
    float h1 = conv_state[1 * 8192 + ch];
    float h2 = conv_state[2 * 8192 + ch];

    __shared__ float smem[4];

    for (int b = 0; b < B; ++b) {
        if (head == 0 && warp == 0) {
            float beta_raw  = ba[b * 64 + lane];
            float alpha_raw = ba[b * 64 + 32 + lane];
            beta_out[b * 32 + lane] = d_sigmoid(beta_raw);
            g_out[b * 32 + lane]    = d_softplus(alpha_raw + dt_bias[lane]) * ssm_a[lane];
        }

        float cur = qkvz[(size_t)b * 12288 + ch];
        float val = d_silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur);

        if (is_qk) {
            float ws = warp_sum(val * val);
            if (lane == 0) smem[warp] = ws;
            __syncthreads();
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            val *= rsqrtf(tot + eps);
            if (head < 16) q_out[(size_t)b * 2048 + ch] = val;
            else           k_out[(size_t)b * 2048 + (ch - 2048)] = val;
            __syncthreads();
        } else {
            v_out[(size_t)b * 4096 + (ch - 4096)] = val;
        }

        h0 = h1; h1 = h2; h2 = cur;
        if (conv_state_snap && b < B - 1) {
            float* snap = conv_state_snap + (size_t)b * 3 * 8192;
            snap[0 * 8192 + ch] = h0;
            snap[1 * 8192 + ch] = h1;
            snap[2 * 8192 + ch] = h2;
        }
    }
    conv_state[0 * 8192 + ch] = h0;
    conv_state[1 * 8192 + ch] = h1;
    conv_state[2 * 8192 + ch] = h2;
}

void hip_ssm_prep(
    hipStream_t stream,
    const float* qkvz, const float* ba, const float* conv_w,
    const float* dt_bias, const float* ssm_a,
    float* conv_state, float* conv_state_snap,
    float* q_out, float* k_out, float* v_out,
    float* g_out, float* beta_out, int B, float eps) {
    k_ssm_conv_l2norm_ba<<<64, 128, 0, stream>>>(
        qkvz, ba, conv_w, dt_bias, ssm_a, conv_state, conv_state_snap,
        q_out, k_out, v_out, g_out, beta_out, B, eps);
}

// GDN recurrent kernel: 32 heads x 128 cols -> 32 blocks of 4 warps (or 128 blocks of 1 warp = 4 blocks/head!)
// Let's launch 32 blocks (one per head), each block has 128 threads = 4 warps, each warp owns 32 cols?
// Better occupancy on 32 CUs: launch 32 heads * 4 col-groups = 128 blocks, each block has 4 warps (128 threads),
// each warp handles 8 columns? Wait: 1 warp = 32 lanes; if 1 warp handles 1 column (32 lanes x 4 rows = 128 rows),
// then 4 warps handle 4 columns -> 32 blocks per head = 1024 blocks! Each thread holds ONLY 4 state floats in registers!
// Total state read = 32 * 128 * 128 * 4B = 2 MiB -> at 623 GB/s takes 3.2 microseconds!!
__global__ void k_gdn_step(
    const float* __restrict__ q,          // [B, 16, 128]
    const float* __restrict__ k,          // [B, 16, 128]
    const float* __restrict__ v,          // [B, 32, 128]
    const float* __restrict__ g,          // [B, 32]
    const float* __restrict__ beta,       // [B, 32]
    float* __restrict__ ssm_state,        // [32, 128, 128]
    float* __restrict__ ssm_state_snap,   // optional [B, 32, 128, 128]
    float* __restrict__ attn_out,         // [B, 32, 128]
    int B) {
    // grid: (32 heads, 32 col_groups) -> 1024 blocks, blockDim = 128 (4 warps = 4 cols per block)
    int h    = blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col  = blockIdx.y * 4 + warp; // 0..127
    int hk   = h & 15;                // h % 16 (verified against gated_delta_net.cu!)
    const float scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    float* s_col = ssm_state + ((size_t)h * 128 + col) * 128;
    float4 s = *reinterpret_cast<const float4*>(s_col + lane * 4);

    for (int t = 0; t < B; ++t) {
        const float* qt = q + ((size_t)t * 16 + hk) * 128;
        const float* kt = k + ((size_t)t * 16 + hk) * 128;
        float v_col = v[((size_t)t * 32 + h) * 128 + col];
        float g_val = __expf(g[t * 32 + h]);
        float b_val = beta[t * 32 + h];

        float4 kv = *reinterpret_cast<const float4*>(kt + lane * 4);
        float4 qv = *reinterpret_cast<const float4*>(qt + lane * 4);

        float kv_dot = s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w;
        kv_dot = warp_sum(kv_dot);

        float delta = (v_col - g_val * kv_dot) * b_val;

        s.x = fmaf(g_val, s.x, kv.x * delta);
        s.y = fmaf(g_val, s.y, kv.y * delta);
        s.z = fmaf(g_val, s.z, kv.z * delta);
        s.w = fmaf(g_val, s.w, kv.w * delta);

        float q_dot = s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w;
        q_dot = warp_sum(q_dot);

        if (lane == 0) {
            attn_out[((size_t)t * 32 + h) * 128 + col] = q_dot * scale;
        }
        if (ssm_state_snap && t < B - 1) {
            float* snap_col = ssm_state_snap + ((size_t)t * 32 * 128 + h * 128 + col) * 128;
            *reinterpret_cast<float4*>(snap_col + lane * 4) = s;
        }
    }
    *reinterpret_cast<float4*>(s_col + lane * 4) = s;
}

__global__ void k_ssm_gated_norm(
    const float* __restrict__ attn_out,   // [B, 32, 128]
    const float* __restrict__ qkvz,       // [B, 12288] (z at +8192)
    const float* __restrict__ norm_w,     // [128]
    float* __restrict__ out_normed,       // [B, 4096] (optional if out_q8 != nullptr)
    block_q8_1* __restrict__ out_q8,      // [B, 128] optional fused Q8_1 output
    int B, float eps) {
    // 1 warp (32 lanes, 4 contiguous 32-elem blocks = 128) per (token b, head h)
    int gw   = blockIdx.x;
    int b    = gw >> 5;
    int h    = gw & 31;
    int lane = threadIdx.x;

    const float* x = attn_out + ((size_t)b * 32 + h) * 128;
    const float* z = qkvz     + (size_t)b * 12288 + 8192 + h * 128;

    float xv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        float v = x[blk * 32 + lane];
        xv[blk] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    float* dst = out_normed ? (out_normed + ((size_t)b * 32 + h) * 128) : nullptr;
    block_q8_1* dq = out_q8 ? (out_q8 + ((size_t)b * 32 + h) * 4) : nullptr;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int d = blk * 32 + lane;
        float ov = xv[blk] * inv * norm_w[d] * d_sigmoid(z[d]);
        if (dst) dst[d] = ov;
        if (dq) {
            float amax = warp_max(fabsf(ov));
            float sc = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(ov * id)));
            dq[blk].qs[lane] = (int8_t)q;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor(sum_q, off, 32);
            if (lane == 0) {
                dq[blk].d = sc;
                dq[blk].s = sc * (float)sum_q;
            }
        }
    }
}

static float* g_gdn_tmp = nullptr;
static int    g_gdn_cap = 0;

void hip_gdn_and_norm(
    hipStream_t stream,
    const float* q, const float* k, const float* v,
    const float* g, const float* beta, const float* qkvz,
    const float* ssm_norm_w, float* ssm_state, float* ssm_state_snap,
    float* out_normed, int B, float eps, bool quant_q8_out) {
    if (B > g_gdn_cap) {
        if (g_gdn_tmp) HIP_CHECK(hipFree(g_gdn_tmp));
        g_gdn_cap = std::max(B, 512);
        HIP_CHECK(hipMalloc(&g_gdn_tmp, (size_t)g_gdn_cap * 4096 * sizeof(float)));
    }
    dim3 grid(32, 32);
    k_gdn_step<<<grid, 128, 0, stream>>>(q, k, v, g, beta, ssm_state, ssm_state_snap, g_gdn_tmp, B);
    block_q8_1* xq = quant_q8_out ? ensure_q8_1_buf((size_t)B * 128) : nullptr;
    k_ssm_gated_norm<<<B * 32, 32, 0, stream>>>(
        g_gdn_tmp, qkvz, ssm_norm_w, quant_q8_out ? nullptr : out_normed, xq, B, eps);
}

// ============================================================================
// QSA Full Attention + Indexer Kernels (10 layers + blk.40)
// ============================================================================

__device__ __forceinline__ void apply_imrope_64_inplace(float* vec, int pos, float rope_theta, int lane) {
    // lane 0..31 handles pair (lane, lane + 32)
    float freq = powf(rope_theta, -2.0f * (float)lane / 64.0f);
    float ang  = (float)pos * freq;
    float c, s;
    sincosf(ang, &s, &c);
    float x0 = vec[lane];
    float x1 = vec[lane + 32];
    vec[lane]      = x0 * c - x1 * s;
    vec[lane + 32] = x0 * s + x1 * c;
}

__device__ __forceinline__ void quantize_256_to_q8_0(const float* src, block_q8_0* dst_8blks, int lane) {
    // 1 warp (32 lanes): iterate over 8 blocks of 32 elements each
    for (int b = 0; b < 8; ++b) {
        float v = src[b * 32 + lane];
        float amax = warp_max(fabsf(v));
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        if (lane == 0) {
            __half dh = __float2half(d);
            memcpy(&dst_8blks[b].d, &dh, 2);
        }
        dst_8blks[b].qs[lane] = (int8_t)q;
    }
}

__device__ __forceinline__ uint16_t d_fp32_to_fp16(float x) {
    __half h = __float2half(x);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

// ============================================================================
// TurboQuant (arXiv:2504.19874) Wave32 In-Register WHT + Lloyd-Max + 1-bit QJL
// Exact d=256 sphere Lloyd-Max centroids (sign-magnitude encoding) & 2-stage WHT
// ============================================================================
static constexpr float TQ_QJL_SCALE = 0.07825567f; // E[||g||_2] / (256 * sqrt(2/pi))

// Deterministic SHA-256 nothing-up-my-sleeve 256-bit sign flip masks (8 x 32 bits)
__device__ __forceinline__ float d_apply_sign_bit(float x, uint32_t mask, int lane) {
    uint32_t bits = __float_as_uint(x);
    uint32_t flip = (~(mask >> lane) & 1u) << 31;
    return __uint_as_float(bits ^ flip);
}

__device__ __forceinline__ void d_wht256_inplace(float v[8], int lane) {
    // 3 intra-lane butterfly stages (H_8 across blk = 0..7)
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];

    v[0] = a0 + a2; v[2] = a0 - a2;
    v[1] = a1 + a3; v[3] = a1 - a3;
    v[4] = a4 + a6; v[6] = a4 - a6;
    v[5] = a5 + a7; v[7] = a5 - a7;

    a0 = v[0] + v[4]; a4 = v[0] - v[4];
    a1 = v[1] + v[5]; a5 = v[1] - v[5];
    a2 = v[2] + v[6]; a6 = v[2] - v[6];
    a3 = v[3] + v[7]; a7 = v[3] - v[7];
    v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3;
    v[4] = a4; v[5] = a5; v[6] = a6; v[7] = a7;

    // 5 inter-lane butterfly stages (H_32 across lane = 0..31) with 8x ILP
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        bool neg = (lane & off) != 0;
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            float o = __shfl_xor(v[blk], off, 32);
            v[blk] = neg ? (o - v[blk]) : (v[blk] + o);
        }
    }
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) v[blk] *= 0.0625f; // 1 / sqrt(256)
}

__device__ __forceinline__ void d_tq_apply_signs(float v[8], int lane,
                                                 uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3,
                                                 uint32_t m4, uint32_t m5, uint32_t m6, uint32_t m7) {
    v[0] = d_apply_sign_bit(v[0], m0, lane);
    v[1] = d_apply_sign_bit(v[1], m1, lane);
    v[2] = d_apply_sign_bit(v[2], m2, lane);
    v[3] = d_apply_sign_bit(v[3], m3, lane);
    v[4] = d_apply_sign_bit(v[4], m4, lane);
    v[5] = d_apply_sign_bit(v[5], m5, lane);
    v[6] = d_apply_sign_bit(v[6], m6, lane);
    v[7] = d_apply_sign_bit(v[7], m7, lane);
}

// Primary orthogonal rotation R = H~ * D2 * H~ * D1
__device__ __forceinline__ void d_tq_rot_R(float v[8], int lane) {
    d_tq_apply_signs(v, lane,
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u);
    d_wht256_inplace(v, lane);
    d_tq_apply_signs(v, lane,
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u);
    d_wht256_inplace(v, lane);
}

// Exact inverse orthogonal rotation R^T = D1 * H~ * D2 * H~
__device__ __forceinline__ void d_tq_rot_R_inv(float v[8], int lane) {
    d_wht256_inplace(v, lane);
    d_tq_apply_signs(v, lane,
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u);
    d_wht256_inplace(v, lane);
    d_tq_apply_signs(v, lane,
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u);
}

// Independent orthogonal QJL projection R_qjl = H~ * D4 * H~ * D3
__device__ __forceinline__ void d_tq_rot_QJL(float v[8], int lane) {
    d_tq_apply_signs(v, lane,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u);
    d_wht256_inplace(v, lane);
    d_tq_apply_signs(v, lane,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau);
    d_wht256_inplace(v, lane);
}

// Sign-magnitude Lloyd-Max (d=256 sphere) quantize/dequantize helpers
__device__ __forceinline__ uint32_t d_tq_quant_b2(float z, float& c_out) {
    float az = fabsf(z);
    uint32_t m = (az > 0.9802519f) ? 1u : 0u;
    float mag  = m ? 1.5078594f : 0.4526443f;
    bool pos   = (z >= 0.0f);
    c_out = pos ? mag : -mag;
    return (pos ? 2u : 0u) | m;
}

__device__ __forceinline__ float d_tq_dequant_b2(uint32_t idx) {
    float mag = (idx & 1u) ? 1.5078594f : 0.4526443f;
    return (idx & 2u) ? mag : -mag;
}

__device__ __forceinline__ float d_tq_dequant_b3_mag(uint32_t m) {
    float v01 = (m & 1u) ? 0.7548701f : 0.2448379f;
    float v23 = (m & 1u) ? 2.1419126f : 1.3405063f;
    return (m & 2u) ? v23 : v01;
}

__device__ __forceinline__ uint32_t d_tq_quant_b3(float z, float& c_out) {
    float az = fabsf(z);
    uint32_t m = (az > 1.0476882f) ? ((az > 1.7412095f) ? 3u : 2u)
                                   : ((az > 0.4998540f) ? 1u : 0u);
    float mag = d_tq_dequant_b3_mag(m);
    bool pos  = (z >= 0.0f);
    c_out = pos ? mag : -mag;
    return (pos ? 4u : 0u) | m;
}

__device__ __forceinline__ float d_tq_dequant_b3(uint32_t idx) {
    float mag = d_tq_dequant_b3_mag(idx & 3u);
    return (idx & 4u) ? mag : -mag;
}

__device__ __forceinline__ uint32_t d_tq_quant_b4(float z) {
    float az = fabsf(z);
    uint32_t m;
    if (az > 1.0966586f) {
        if (az > 1.8351257f) m = (az > 2.3847461f) ? 7u : 6u;
        else                 m = (az > 1.4324227f) ? 5u : 4u;
    } else {
        if (az > 0.5217715f) m = (az > 0.7981731f) ? 3u : 2u;
        else                 m = (az > 0.2580020f) ? 1u : 0u;
    }
    return ((z >= 0.0f) ? 8u : 0u) | m;
}

__device__ __forceinline__ float d_tq_b4_lut_val(int lane) {
    constexpr float C4_POS[8] = {
        0.1283140f, 0.3876900f, 0.6558529f, 0.9404933f,
        1.2528239f, 1.6120214f, 2.0582300f, 2.7112622f
    };
    return C4_POS[lane & 7];
}

__device__ __forceinline__ void quantize_256_to_tq4_k(const float* src, block_tq4_k* dst, int lane) {
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        float x = src[blk * 32 + lane];
        v[blk] = x;
        ss = fmaf(x, x, ss);
    }
    float gamma = sqrtf(warp_sum(ss));
    uint16_t gamma_h = d_fp32_to_fp16(gamma);
    float gamma_q = d_fp16_to_fp32(gamma_h);

    d_tq_rot_R(v, lane);

    float inv_sc = (gamma_q > 0.0f) ? (16.0f / gamma_q) : 0.0f;
    float sc     = gamma_q * 0.0625f;

    uint32_t packed = 0u;
    float res[8];
    float rs = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        float c;
        uint32_t idx = d_tq_quant_b3(v[blk] * inv_sc, c);
        packed |= (idx << (blk * 3));
        float r = v[blk] - sc * c;
        res[blk] = r;
        rs = fmaf(r, r, rs);
    }
    float rho = (gamma_q > 0.0f) ? sqrtf(warp_sum(rs)) : 0.0f;
    uint16_t rho_h = d_fp32_to_fp16(rho);

    d_tq_rot_QJL(res, lane);
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        if (res[blk] >= 0.0f) packed |= (1u << (24 + blk));
    }

    if (lane == 0) {
        dst->gamma = gamma_h;
        dst->rho   = rho_h;
    }
    dst->packed[lane] = packed;
}

__device__ __forceinline__ void quantize_256_to_tq4_v(const float* src, block_tq4_v* dst, int lane) {
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        float x = src[blk * 32 + lane];
        v[blk] = x;
        ss = fmaf(x, x, ss);
    }
    float gamma = sqrtf(warp_sum(ss));
    uint16_t gamma_h = d_fp32_to_fp16(gamma);
    float gamma_q = d_fp16_to_fp32(gamma_h);

    d_tq_rot_R(v, lane);

    float inv_sc = (gamma_q > 0.0f) ? (16.0f / gamma_q) : 0.0f;
    uint32_t packed = 0u;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        uint32_t idx = d_tq_quant_b4(v[blk] * inv_sc);
        packed |= (idx << (blk * 4));
    }

    if (lane == 0) {
        dst->gamma = gamma_h;
        dst->pad   = 0;
    }
    dst->packed[lane] = packed;
}

__device__ __forceinline__ void quantize_256_to_tq3_k(const float* src, block_tq3_k* dst, int lane) {
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        float x = src[blk * 32 + lane];
        v[blk] = x;
        ss = fmaf(x, x, ss);
    }
    float gamma = sqrtf(warp_sum(ss));
    uint16_t gamma_h = d_fp32_to_fp16(gamma);
    float gamma_q = d_fp16_to_fp32(gamma_h);

    d_tq_rot_R(v, lane);

    float inv_sc = (gamma_q > 0.0f) ? (16.0f / gamma_q) : 0.0f;
    float sc     = gamma_q * 0.0625f;

    uint32_t mse_w = 0u;
    float res[8];
    float rs = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        float c;
        uint32_t idx = d_tq_quant_b2(v[blk] * inv_sc, c);
        mse_w |= (idx << (blk * 2));
        float r = v[blk] - sc * c;
        res[blk] = r;
        rs = fmaf(r, r, rs);
    }
    float rho = (gamma_q > 0.0f) ? sqrtf(warp_sum(rs)) : 0.0f;
    uint16_t rho_h = d_fp32_to_fp16(rho);

    d_tq_rot_QJL(res, lane);
    uint32_t qjl_b = 0u;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        if (res[blk] >= 0.0f) qjl_b |= (1u << blk);
    }

    if (lane == 0) {
        dst->gamma = gamma_h;
        dst->rho   = rho_h;
    }
    dst->mse[lane] = (uint16_t)mse_w;
    dst->qjl[lane] = (uint8_t)qjl_b;
}

__device__ __forceinline__ void quantize_256_to_tq3_v(const float* src, block_tq3_v* dst, int lane) {
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        float x = src[blk * 32 + lane];
        v[blk] = x;
        ss = fmaf(x, x, ss);
    }
    float gamma = sqrtf(warp_sum(ss));
    uint16_t gamma_h = d_fp32_to_fp16(gamma);
    float gamma_q = d_fp16_to_fp32(gamma_h);

    d_tq_rot_R(v, lane);

    float inv_sc = (gamma_q > 0.0f) ? (16.0f / gamma_q) : 0.0f;
    uint32_t lo_w = 0u;
    uint32_t hi_b = 0u;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        float c_unused;
        uint32_t idx = d_tq_quant_b3(v[blk] * inv_sc, c_unused);
        lo_w |= ((idx & 3u) << (blk * 2));
        if (idx & 4u) hi_b |= (1u << blk);
    }

    if (lane == 0) {
        dst->gamma = gamma_h;
        dst->pad   = 0;
    }
    dst->lo[lane] = (uint16_t)lo_w;
    dst->hi[lane] = (uint8_t)hi_b;
}

template <KvCacheType KV_T>
__global__ void k_qsa_qkv_prep(
    const float* __restrict__ qcur_full, // [B, 16 * 512]
    const float* __restrict__ k_in,      // [B, 2 * 256]
    const float* __restrict__ v_in,      // [B, 2 * 256]
    const float* __restrict__ q_norm_w,  // [256]
    const float* __restrict__ k_norm_w,  // [256]
    float* __restrict__ q_out,           // [B, 16, 256]
    float* __restrict__ gate_out,        // [B, 16, 256]
    void* __restrict__ k_cache,          // [max_ctx, 2, ...]
    void* __restrict__ v_cache,          // [max_ctx, 2, ...]
    int pos_start_val, const DynamicStepParams* d_dyn, int B, float eps, float rope_theta) {
    int pos_start = d_dyn ? d_dyn->pos_start : pos_start_val;
    int gw   = blockIdx.x;
    int b    = gw / 20;
    int w    = gw % 20;
    int lane = threadIdx.x;
    int pos  = pos_start + b;

    __shared__ float smem[256];

    if (w < 16) {
        int h = w;
        const float* q_src = qcur_full + ((size_t)b * 16 + h) * 512;
        const float* g_src = q_src + 256;
        float* q_dst = q_out    + ((size_t)b * 16 + h) * 256;
        float* g_dst = gate_out + ((size_t)b * 16 + h) * 256;

        float ss = 0.0f;
        for (int i = lane; i < 256; i += 32) {
            float qv = q_src[i];
            smem[i] = qv;
            g_dst[i] = g_src[i];
            ss += qv * qv;
        }
        ss = warp_sum(ss);
        float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
        for (int i = lane; i < 256; i += 32) {
            smem[i] = smem[i] * inv * q_norm_w[i];
        }
        __syncwarp();
        apply_imrope_64_inplace(smem, pos, rope_theta, lane);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) q_dst[i] = smem[i];
    } else if (w < 18) {
        int h = w - 16;
        const float* k_src = k_in + ((size_t)b * 2 + h) * 256;
        float ss = 0.0f;
        for (int i = lane; i < 256; i += 32) {
            float kv = k_src[i];
            smem[i] = kv;
            ss += kv * kv;
        }
        ss = warp_sum(ss);
        float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
        for (int i = lane; i < 256; i += 32) {
            smem[i] = smem[i] * inv * k_norm_w[i];
        }
        __syncwarp();
        apply_imrope_64_inplace(smem, pos, rope_theta, lane);
        __syncwarp();
        size_t slot = (size_t)pos * 2 + h;
        if constexpr (KV_T == KvCacheType::Q8_0) {
            block_q8_0* kdst = reinterpret_cast<block_q8_0*>(k_cache) + slot * 8;
            quantize_256_to_q8_0(smem, kdst, lane);
        } else if constexpr (KV_T == KvCacheType::TQ4) {
            block_tq4_k* kdst = reinterpret_cast<block_tq4_k*>(k_cache) + slot;
            quantize_256_to_tq4_k(smem, kdst, lane);
        } else {
            block_tq3_k* kdst = reinterpret_cast<block_tq3_k*>(k_cache) + slot;
            quantize_256_to_tq3_k(smem, kdst, lane);
        }
    } else {
        int h = w - 18;
        const float* v_src = v_in + ((size_t)b * 2 + h) * 256;
        size_t slot = (size_t)pos * 2 + h;
        if constexpr (KV_T == KvCacheType::Q8_0) {
            block_q8_0* vdst = reinterpret_cast<block_q8_0*>(v_cache) + slot * 8;
            quantize_256_to_q8_0(v_src, vdst, lane);
        } else if constexpr (KV_T == KvCacheType::TQ4) {
            block_tq4_v* vdst = reinterpret_cast<block_tq4_v*>(v_cache) + slot;
            quantize_256_to_tq4_v(v_src, vdst, lane);
        } else {
            block_tq3_v* vdst = reinterpret_cast<block_tq3_v*>(v_cache) + slot;
            quantize_256_to_tq3_v(v_src, vdst, lane);
        }
    }
}

void hip_qsa_qkv_prep(
    hipStream_t stream,
    const float* qcur_full, const float* k_in, const float* v_in,
    const float* q_norm_w, const float* k_norm_w,
    float* q_out, float* gate_out,
    void* k_cache, void* v_cache, KvCacheType kv_type,
    int pos_start, const DynamicStepParams* d_dyn, int B, float eps, float rope_theta) {
    switch (kv_type) {
        case KvCacheType::Q8_0:
            k_qsa_qkv_prep<KvCacheType::Q8_0><<<B * 20, 32, 0, stream>>>(
                qcur_full, k_in, v_in, q_norm_w, k_norm_w,
                q_out, gate_out, k_cache, v_cache, pos_start, d_dyn, B, eps, rope_theta);
            break;
        case KvCacheType::TQ4:
            k_qsa_qkv_prep<KvCacheType::TQ4><<<B * 20, 32, 0, stream>>>(
                qcur_full, k_in, v_in, q_norm_w, k_norm_w,
                q_out, gate_out, k_cache, v_cache, pos_start, d_dyn, B, eps, rope_theta);
            break;
        case KvCacheType::TQ3:
            k_qsa_qkv_prep<KvCacheType::TQ3><<<B * 20, 32, 0, stream>>>(
                qcur_full, k_in, v_in, q_norm_w, k_norm_w,
                q_out, gate_out, k_cache, v_cache, pos_start, d_dyn, B, eps, rope_theta);
            break;
    }
}

__global__ void k_qsa_idx_store_and_q(
    const float* __restrict__ idx_k_raw_in, // [B, 128]
    const float* __restrict__ idx_q_in,     // [B, 4, 128]
    const float* __restrict__ idx_q_norm_w, // [128]
    float* __restrict__ idx_k_raw_cache,    // [1024, 128]
    float* __restrict__ idx_q_out,          // [B, 4, 128]
    int pos_start_val, const DynamicStepParams* d_dyn, int B, float eps, float rope_theta) {
    int pos_start = d_dyn ? d_dyn->pos_start : pos_start_val;
    int gw   = blockIdx.x;
    int b    = gw / 5;
    int w    = gw % 5;
    int lane = threadIdx.x;
    int pos  = pos_start + b;

    if (w == 0) {
        const float* src = idx_k_raw_in + (size_t)b * 128;
        float* dst = idx_k_raw_cache + (size_t)(pos & 1023) * 128;
        *reinterpret_cast<float4*>(dst + lane * 4) = *reinterpret_cast<const float4*>(src + lane * 4);
    } else {
        int h = w - 1;
        __shared__ float smem[128];
        const float* src = idx_q_in  + ((size_t)b * 4 + h) * 128;
        float* dst       = idx_q_out + ((size_t)b * 4 + h) * 128;
        float ss = 0.0f;
        for (int i = lane; i < 128; i += 32) {
            float v = src[i];
            smem[i] = v;
            ss += v * v;
        }
        ss = warp_sum(ss);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        for (int i = lane; i < 128; i += 32) smem[i] = smem[i] * inv * idx_q_norm_w[i];
        __syncwarp();
        apply_imrope_64_inplace(smem, pos, rope_theta, lane);
        __syncwarp();
        for (int i = lane; i < 128; i += 32) dst[i] = smem[i];
    }
}

__global__ void k_qsa_idx_pool_build(
    const float* __restrict__ idx_k_raw_cache, // [1024, 128]
    const float* __restrict__ idx_k_norm_w,    // [128]
    float* __restrict__ idx_k_pool_cache,      // [max_ctx/4, 128]
    int pos_start_val, const DynamicStepParams* d_dyn, int B, float eps, float rope_theta) {
    int pos_start = d_dyn ? d_dyn->pos_start : pos_start_val;
    int first_pool = pos_start / 4;
    int n_pools    = (pos_start + B) / 4 - first_pool;
    if ((int)blockIdx.x >= n_pools) return;
    int p = first_pool + blockIdx.x;
    int lane = threadIdx.x;
    __shared__ float smem[128];
    int p0 = p * 4;

    float ss = 0.0f;
    for (int i = lane; i < 128; i += 32) {
        float m = 0.25f * (idx_k_raw_cache[(size_t)((p0 + 0) & 1023) * 128 + i] +
                           idx_k_raw_cache[(size_t)((p0 + 1) & 1023) * 128 + i] +
                           idx_k_raw_cache[(size_t)((p0 + 2) & 1023) * 128 + i] +
                           idx_k_raw_cache[(size_t)((p0 + 3) & 1023) * 128 + i]);
        smem[i] = m;
        ss += m * m;
    }
    ss = warp_sum(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    for (int i = lane; i < 128; i += 32) smem[i] = smem[i] * inv * idx_k_norm_w[i];
    __syncwarp();
    apply_imrope_64_inplace(smem, p0, rope_theta, lane);
    __syncwarp();
    float* dst = idx_k_pool_cache + (size_t)p * 128;
    for (int i = lane; i < 128; i += 32) dst[i] = smem[i];
}

void hip_qsa_indexer_prep(
    hipStream_t stream,
    const float* idx_k_raw_in, const float* idx_q_in,
    const float* idx_k_norm_w, const float* idx_q_norm_w,
    float* idx_k_raw_cache, float* idx_k_pool_cache, float* idx_q_out,
    int pos_start, const DynamicStepParams* d_dyn, int B, float eps, float rope_theta) {
    k_qsa_idx_store_and_q<<<B * 5, 32, 0, stream>>>(
        idx_k_raw_in, idx_q_in, idx_q_norm_w, idx_k_raw_cache, idx_q_out,
        pos_start, d_dyn, B, eps, rope_theta);

    int max_new_pools = d_dyn ? ((B + 3) / 4 + 1) : ((pos_start + B) / 4 - pos_start / 4);
    if (max_new_pools > 0) {
        k_qsa_idx_pool_build<<<max_new_pools, 32, 0, stream>>>(
            idx_k_raw_cache, idx_k_norm_w, idx_k_pool_cache,
            pos_start, d_dyn, B, eps, rope_theta);
    }
}

__global__ void k_qsa_indexer_score(
    const float* __restrict__ idx_q,      // [B, 4, 128]
    const float* __restrict__ idx_k_pool, // [max_pools, 128]
    float* __restrict__ scores,           // [B, max_pools_vis]
    int pos_start_val, const DynamicStepParams* d_dyn, int max_pools_vis) {
    int pos_start = d_dyn ? d_dyn->pos_start : pos_start_val;
    int b    = blockIdx.y;
    int pos  = pos_start + b;
    if (pos < 2048) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int p    = blockIdx.x * 4 + warp;
    int n_vis_pools = (pos + 1) / 4;
    if (p >= max_pools_vis) return;
    if (p >= n_vis_pools) {
        if (lane == 0) scores[(size_t)b * max_pools_vis + p] = -1e30f;
        return;
    }

    const float* kp = idx_k_pool + (size_t)p * 128;
    float4 kv = *reinterpret_cast<const float4*>(kp + lane * 4);
    float total = 0.0f;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qh = idx_q + ((size_t)b * 4 + h) * 128;
        float4 qv = *reinterpret_cast<const float4*>(qh + lane * 4);
        float dot = qv.x*kv.x + qv.y*kv.y + qv.z*kv.z + qv.w*kv.w;
        dot = warp_sum(dot);
        if (dot > 0.0f) total += dot;
    }
    if (lane == 0) scores[(size_t)b * max_pools_vis + p] = total * scale;
}

__global__ void k_qsa_topk512(
    const float* __restrict__ scores, // [B, max_pools_vis]
    int32_t* __restrict__ topk_out,   // [B, 512]
    int pos_start_val, const DynamicStepParams* d_dyn, int max_pools_vis) {
    int pos_start = d_dyn ? d_dyn->pos_start : pos_start_val;
    int b = blockIdx.x;
    int pos = pos_start + b;
    if (pos < 2048) return;
    int n_vis = (pos + 1) / 4;
    int32_t* out = topk_out + (size_t)b * 512;

    if (n_vis <= 512) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            out[i] = (i < n_vis) ? i : -1;
        }
        return;
    }

    const float* sc = scores + (size_t)b * max_pools_vis;
    __shared__ float s_lo, s_hi;
    __shared__ int   s_cnt;
    __shared__ float s_min_arr[8], s_max_arr[8];

    // 1. Find min/max score
    float lmin = 1e30f, lmax = -1e30f;
    for (int i = threadIdx.x; i < n_vis; i += blockDim.x) {
        float v = sc[i];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    float wmax = warp_max(lmax);
    float wmin = -warp_max(-lmin);
    if ((threadIdx.x & 31) == 0) {
        s_min_arr[threadIdx.x >> 5] = wmin;
        s_max_arr[threadIdx.x >> 5] = wmax;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mn = s_min_arr[0], mx = s_max_arr[0];
        for (int w = 1; w < 8; ++w) {
            mn = fminf(mn, s_min_arr[w]);
            mx = fmaxf(mx, s_max_arr[w]);
        }
        s_lo = mn; s_hi = mx;
    }
    __syncthreads();

    // 2. Binary search for threshold where count(sc[i] > mid) ~ 512 (24 iterations -> float precision)
    for (int iter = 0; iter < 24; ++iter) {
        float mid = 0.5f * (s_lo + s_hi);
        int lc = 0;
        for (int i = threadIdx.x; i < n_vis; i += blockDim.x) {
            if (sc[i] > mid) ++lc;
        }
        // Sum across block
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();
        // Warp sum int
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lc += __shfl_xor(lc, off, 32);
        if ((threadIdx.x & 31) == 0) atomicAdd(&s_cnt, lc);
        __syncthreads();
        if (threadIdx.x == 0) {
            if (s_cnt > 512) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    float thresh = s_hi;
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();

    // 3. Emit strictly greater than thresh first
    for (int i = threadIdx.x; i < n_vis; i += blockDim.x) {
        if (sc[i] > thresh) {
            int idx = atomicAdd(&s_cnt, 1);
            if (idx < 512) out[idx] = i;
        }
    }
    __syncthreads();
    // 4. Fill ties (sc[i] >= s_lo && sc[i] <= thresh) up to 512
    for (int i = threadIdx.x; i < n_vis; i += blockDim.x) {
        if (s_cnt >= 512) break;
        if (sc[i] <= thresh && sc[i] >= s_lo - 1e-6f) {
            int idx = atomicAdd(&s_cnt, 1);
            if (idx < 512) out[idx] = i;
        }
    }
}

// Strata QSA_ROWS-inspired multi-query block scorer: reads idx_k_pool ONCE for all B <= 4 verify queries!
template <int NQ>
__global__ void k_qsa_indexer_score_rows(
    const float* __restrict__ idx_q,      // [NQ, 4, 128]
    const float* __restrict__ idx_k_pool, // [max_pools, 128]
    float* __restrict__ scores,           // [NQ, max_pools_vis]
    int pos_start_val, const DynamicStepParams* d_dyn, int max_pools_vis) {
    int pos_start = d_dyn ? d_dyn->pos_start : pos_start_val;
    if (pos_start + NQ - 1 < 2048) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int p    = blockIdx.x * 4 + warp;
    if (p >= max_pools_vis) return;

    int max_vis = (pos_start + NQ) / 4;
    if (p >= max_vis) {
        if (lane == 0) {
            #pragma unroll
            for (int b = 0; b < NQ; ++b) {
                if (pos_start + b >= 2048) scores[(size_t)b * max_pools_vis + p] = -1e30f;
            }
        }
        return;
    }

    const float* kp = idx_k_pool + (size_t)p * 128;
    float4 kv = *reinterpret_cast<const float4*>(kp + lane * 4);
    const float scale = 0.08838834764831845f;

    #pragma unroll
    for (int b = 0; b < NQ; ++b) {
        int pos = pos_start + b;
        if (pos < 2048) continue;
        int n_vis_b = (pos + 1) / 4;
        if (p >= n_vis_b) {
            if (lane == 0) scores[(size_t)b * max_pools_vis + p] = -1e30f;
            continue;
        }
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float* qh = idx_q + ((size_t)b * 4 + h) * 128;
            float4 qv = *reinterpret_cast<const float4*>(qh + lane * 4);
            float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            dot = warp_sum(dot);
            if (dot > 0.0f) total += dot;
        }
        if (lane == 0) scores[(size_t)b * max_pools_vis + p] = total * scale;
    }
}

void hip_qsa_indexer_topk(
    hipStream_t stream,
    const float* idx_q, const float* idx_k_pool,
    float* scores_scratch, int32_t* topk_pools_out,
    int pos_start, const DynamicStepParams* d_dyn, int pool_bucket_max, int B) {
    int max_pools_vis = 0;
    if (d_dyn != nullptr) {
        if (pool_bucket_max <= 0) return;
        max_pools_vis = pool_bucket_max;
    } else {
        int max_pos = pos_start + B - 1;
        if (max_pos < 2048) return;
        max_pools_vis = (max_pos + 1) / 4;
    }
    int nb_x = (max_pools_vis + 3) / 4;
    if (B == 2) {
        k_qsa_indexer_score_rows<2><<<nb_x, 128, 0, stream>>>(idx_q, idx_k_pool, scores_scratch, pos_start, d_dyn, max_pools_vis);
    } else if (B == 3) {
        k_qsa_indexer_score_rows<3><<<nb_x, 128, 0, stream>>>(idx_q, idx_k_pool, scores_scratch, pos_start, d_dyn, max_pools_vis);
    } else if (B == 4) {
        k_qsa_indexer_score_rows<4><<<nb_x, 128, 0, stream>>>(idx_q, idx_k_pool, scores_scratch, pos_start, d_dyn, max_pools_vis);
    } else {
        dim3 grid(nb_x, B);
        k_qsa_indexer_score<<<grid, 128, 0, stream>>>(idx_q, idx_k_pool, scores_scratch, pos_start, d_dyn, max_pools_vis);
    }
    k_qsa_topk512<<<B, 256, 0, stream>>>(scores_scratch, topk_pools_out, pos_start, d_dyn, max_pools_vis);
}

// Flash-Decoding GQA over Q8_0 / TQ4 / TQ3 KV cache (16 Q heads, 2 KV heads, dim 256)
template <KvCacheType KV_T>
__global__ void k_qsa_flash_stage1(
    const float* __restrict__ q,          // [B, 16, 256]
    const void* __restrict__ k_cache,     // [max_ctx, 2, ...]
    const void* __restrict__ v_cache,     // [max_ctx, 2, ...]
    const int32_t* __restrict__ topk_pools, // [B, 512] (used when pos >= 2048)
    float* __restrict__ partials,         // [B, 16, n_splits, 258] (256 o + m + l)
    int pos_start_val, const DynamicStepParams* d_dyn, int n_splits, float kq_scale) {
    int pos_start = d_dyn ? d_dyn->pos_start : pos_start_val;
    int h     = blockIdx.x;
    int sp    = blockIdx.y;
    int b     = blockIdx.z;
    int lane  = threadIdx.x;
    int kv_h  = h >> 3;
    int pos   = pos_start + b;
    bool sparse = (pos >= 2048);

    int total_keys = sparse ? (512 * 4 + ((pos + 1) & 3)) : (pos + 1);
    int k_begin = (total_keys * sp) / n_splits;
    int k_end   = (total_keys * (sp + 1)) / n_splits;

    const float* qh = q + ((size_t)b * 16 + h) * 256;
    float qr[8], acc[8];
    float qq[8];
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        qr[blk]  = qh[blk * 32 + lane];
        acc[blk] = 0.0f;
    }

    if constexpr (KV_T == KvCacheType::Q8_0) {
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) qr[blk] *= kq_scale;
    } else {
        // Rotate Q once: qr = R(q) * (kq_scale / 16), qq = R_qjl(R(q)) * (kq_scale * TQ_QJL_SCALE)
        d_tq_rot_R(qr, lane);
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) qq[blk] = qr[blk];
        d_tq_rot_QJL(qq, lane);
        float sc_mse = kq_scale * 0.0625f;
        float sc_qjl = kq_scale * TQ_QJL_SCALE;
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            qr[blk] *= sc_mse;
            qq[blk] *= sc_qjl;
        }
    }

    float c4_lut = 0.0f;
    if constexpr (KV_T == KvCacheType::TQ4) {
        c4_lut = d_tq_b4_lut_val(lane);
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    const int32_t* pools = sparse ? (topk_pools + (size_t)b * 512) : nullptr;
    int tail_base = ((pos + 1) / 4) * 4;

    for (int ki = k_begin; ki < k_end; ++ki) {
        int kv_pos;
        if (!sparse) {
            kv_pos = ki;
        } else if (ki < 2048) {
            int p = pools[ki >> 2];
            if (p < 0) continue;
            kv_pos = p * 4 + (ki & 3);
        } else {
            kv_pos = tail_base + (ki - 2048);
        }

        size_t slot = (size_t)kv_pos * 2 + kv_h;
        float dot = 0.0f;

        if constexpr (KV_T == KvCacheType::Q8_0) {
            const block_q8_0* kb = reinterpret_cast<const block_q8_0*>(k_cache) + slot * 8;
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                float d = d_fp16_to_fp32(kb[blk].d);
                dot = fmaf(qr[blk], d * (float)kb[blk].qs[lane], dot);
            }
        } else if constexpr (KV_T == KvCacheType::TQ4) {
            const block_tq4_k* kb = reinterpret_cast<const block_tq4_k*>(k_cache) + slot;
            float gamma_k = d_fp16_to_fp32(kb->gamma);
            float rho_k   = d_fp16_to_fp32(kb->rho);
            uint32_t w    = kb->packed[lane];
            float dot_mse = 0.0f;
            float dot_qjl = 0.0f;
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                float c = d_tq_dequant_b3((w >> (blk * 3)) & 7u);
                dot_mse = fmaf(qr[blk], c, dot_mse);
                float qv = ((w >> (24 + blk)) & 1u) ? qq[blk] : -qq[blk];
                dot_qjl += qv;
            }
            dot = fmaf(gamma_k, dot_mse, rho_k * dot_qjl);
        } else {
            const block_tq3_k* kb = reinterpret_cast<const block_tq3_k*>(k_cache) + slot;
            float gamma_k = d_fp16_to_fp32(kb->gamma);
            float rho_k   = d_fp16_to_fp32(kb->rho);
            uint32_t mw   = kb->mse[lane];
            uint32_t qb   = kb->qjl[lane];
            float dot_mse = 0.0f;
            float dot_qjl = 0.0f;
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                float c = d_tq_dequant_b2((mw >> (blk * 2)) & 3u);
                dot_mse = fmaf(qr[blk], c, dot_mse);
                float qv = ((qb >> blk) & 1u) ? qq[blk] : -qq[blk];
                dot_qjl += qv;
            }
            dot = fmaf(gamma_k, dot_mse, rho_k * dot_qjl);
        }
        dot = warp_sum(dot);

        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float p_w   = __expf(dot - m_new);
        l_sum = l_sum * alpha + p_w;
        m_max = m_new;

        if constexpr (KV_T == KvCacheType::Q8_0) {
            const block_q8_0* vb = reinterpret_cast<const block_q8_0*>(v_cache) + slot * 8;
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                float d = d_fp16_to_fp32(vb[blk].d);
                acc[blk] = fmaf(acc[blk], alpha, p_w * d * (float)vb[blk].qs[lane]);
            }
        } else if constexpr (KV_T == KvCacheType::TQ4) {
            const block_tq4_v* vb = reinterpret_cast<const block_tq4_v*>(v_cache) + slot;
            float pw_g = p_w * d_fp16_to_fp32(vb->gamma);
            uint32_t w = vb->packed[lane];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                uint32_t idx = (w >> (blk * 4)) & 15u;
                float mag = __shfl(c4_lut, (int)(idx & 7u), 32);
                float val = (idx & 8u) ? mag : -mag;
                acc[blk] = fmaf(acc[blk], alpha, pw_g * val);
            }
        } else {
            const block_tq3_v* vb = reinterpret_cast<const block_tq3_v*>(v_cache) + slot;
            float pw_g  = p_w * d_fp16_to_fp32(vb->gamma);
            uint32_t lw = vb->lo[lane];
            uint32_t hb = vb->hi[lane];
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                float mag = d_tq_dequant_b3_mag((lw >> (blk * 2)) & 3u);
                float val = ((hb >> blk) & 1u) ? mag : -mag;
                acc[blk] = fmaf(acc[blk], alpha, pw_g * val);
            }
        }
    }

    float* dst = partials + (((size_t)b * 16 + h) * n_splits + sp) * 258;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) dst[blk * 32 + lane] = acc[blk];
    if (lane == 0) {
        dst[256] = m_max;
        dst[257] = l_sum;
    }
}

// Split-K stage 2: combine splits (+ optional single inverse WHT R^T for TurboQuant)
// + multiply by sigmoid(gate) -> out[B, 4096] (+ optional fused Q8_1!)
template <bool INV_WHT>
__global__ void k_qsa_flash_stage2(
    const float* __restrict__ partials, // [B, 16, n_splits, 258]
    const float* __restrict__ gate,     // [B, 16, 256]
    float* __restrict__ out,            // [B, 16, 256] (optional if out_q8 != nullptr)
    block_q8_1* __restrict__ out_q8,    // [B, 128] optional fused Q8_1 output
    int n_splits) {
    int h    = blockIdx.x;
    int b    = blockIdx.y;
    int lane = threadIdx.x; // 0..31 -> 8 dims

    const float* base = partials + ((size_t)b * 16 + h) * n_splits * 258;
    float m_tot = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = base[sp * 258 + 256];
        if (m > m_tot) m_tot = m;
    }

    float l_tot = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int sp = 0; sp < n_splits; ++sp) {
        const float* p = base + sp * 258;
        float m = p[256];
        float l = p[257];
        if (l <= 0.0f) continue;
        float w = __expf(m - m_tot);
        l_tot += l * w;
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            acc[blk] += p[blk * 32 + lane] * w;
        }
    }

    if constexpr (INV_WHT) {
        // Transform accumulated V sum back from rotated WHT space ONCE!
        d_tq_rot_R_inv(acc, lane);
    }

    float inv_l = (l_tot > 0.0f) ? ((INV_WHT ? 0.0625f : 1.0f) / l_tot) : 0.0f;
    const float* gh = gate + ((size_t)b * 16 + h) * 256;
    float* oh       = out ? (out + ((size_t)b * 16 + h) * 256) : nullptr;
    block_q8_1* dq  = out_q8 ? (out_q8 + ((size_t)b * 16 + h) * 8) : nullptr;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        int d = blk * 32 + lane;
        float ov = (acc[blk] * inv_l) * d_sigmoid(gh[d]);
        if (oh) oh[d] = ov;
        if (dq) {
            float amax = warp_max(fabsf(ov));
            float sc = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(ov * id)));
            dq[blk].qs[lane] = (int8_t)q;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor(sum_q, off, 32);
            if (lane == 0) {
                dq[blk].d = sc;
                dq[blk].s = sc * (float)sum_q;
            }
        }
    }
}

void hip_qsa_flash_attn(
    hipStream_t stream,
    const float* q, const float* gate,
    const void* k_cache, const void* v_cache, KvCacheType kv_type,
    const int32_t* topk_pools, float* out, float* partial_scratch,
    int pos_start, const DynamicStepParams* d_dyn, int B, float kq_scale, bool quant_q8_out) {
    int n_splits = 1;
    if (d_dyn != nullptr) {
        n_splits = (B == 1) ? 8 : 4;
    } else {
        int max_len = std::min(pos_start + B, 2051);
        n_splits = (B == 1) ? std::min(16, std::max(1, (max_len + 63) / 64))
                            : std::min(4,  std::max(1, (max_len + 255) / 256));
    }
    dim3 g1(16, n_splits, B);
    dim3 g2(16, B);
    block_q8_1* xq = quant_q8_out ? ensure_q8_1_buf((size_t)B * 128) : nullptr;
    switch (kv_type) {
        case KvCacheType::Q8_0:
            k_qsa_flash_stage1<KvCacheType::Q8_0><<<g1, 32, 0, stream>>>(
                q, k_cache, v_cache, topk_pools, partial_scratch, pos_start, d_dyn, n_splits, kq_scale);
            k_qsa_flash_stage2<false><<<g2, 32, 0, stream>>>(
                partial_scratch, gate, quant_q8_out ? nullptr : out, xq, n_splits);
            break;
        case KvCacheType::TQ4:
            k_qsa_flash_stage1<KvCacheType::TQ4><<<g1, 32, 0, stream>>>(
                q, k_cache, v_cache, topk_pools, partial_scratch, pos_start, d_dyn, n_splits, kq_scale);
            k_qsa_flash_stage2<true><<<g2, 32, 0, stream>>>(
                partial_scratch, gate, quant_q8_out ? nullptr : out, xq, n_splits);
            break;
        case KvCacheType::TQ3:
            k_qsa_flash_stage1<KvCacheType::TQ3><<<g1, 32, 0, stream>>>(
                q, k_cache, v_cache, topk_pools, partial_scratch, pos_start, d_dyn, n_splits, kq_scale);
            k_qsa_flash_stage2<true><<<g2, 32, 0, stream>>>(
                partial_scratch, gate, quant_q8_out ? nullptr : out, xq, n_splits);
            break;
    }
}

// ============================================================================
// Hybrid MoE Router + GPU/CPU Dispatch + GPU MoE Execution (VRAM + Zero-Copy!)
// ============================================================================

// Warp-parallel-per-token MoE router + top-8 + dispatch: ALL B<=8 tokens run in parallel with ZERO barriers in routing!
__global__ void k_moe_route_and_dispatch(
    const float* __restrict__ router_logits, // [B, 256]
    const float* __restrict__ x_in,          // [B, 2048]
    const ExpertDesc* __restrict__ exps,     // [256]
    GpuMoeList* __restrict__ gpu_list,
    float* __restrict__ moe_out_to_zero,     // [B, n_embd]
    HybridMailbox* __restrict__ mb,
    uint32_t step_id_val, const DynamicStepParams* d_dyn, uint32_t layer_off,
    int layer_idx, int B, int n_embd,
    float cpu_ram_share_val, uint32_t* __restrict__ expert_hits) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5; // 0..7 (1 warp per token b!)
    const int lane = tid & 31;
    uint32_t step_id = d_dyn ? (d_dyn->step_base + layer_off) : step_id_val;
    float cpu_ram_share = d_dyn ? d_dyn->cpu_ram_share : cpu_ram_share_val;

    // Vectorized float4 zero of moe_out (do NOT touch PCIe mb->x_in unless n_cpu_tasks > 0!)
    if (moe_out_to_zero) {
        int total_v4 = (B * n_embd) >> 2;
        float4* dst4 = reinterpret_cast<float4*>(moe_out_to_zero);
        float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid; i < total_v4; i += 256) dst4[i] = z4;
    }

    __shared__ int      s_gpu_map[256];
    __shared__ int      s_ram_map[256];
    __shared__ int      s_ram_exp[64];
    __shared__ uint32_t s_ram_mask[64];
    __shared__ float    s_ram_wt[64][8];
    __shared__ float    s_top_v[8][8];
    __shared__ int      s_top_i[8][8];
    __shared__ int      s_cpu_tasks;

    s_gpu_map[tid] = -1;
    s_ram_map[tid] = -1;

    // All B <= 8 tokens compute softmax + top-8 IN PARALLEL in registers (ZERO __syncthreads!)
    if (warp < B) {
        const float* rl = router_logits + warp * 256;
        float p[8];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = rl[j * 32 + lane];
            p[j] = v;
            mx = fmaxf(mx, v);
        }
        mx = warp_max(mx);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p[j] = __expf(p[j] - mx);
            sum += p[j];
        }
        float inv_s = 1.0f / warp_sum(sum);
        #pragma unroll
        for (int j = 0; j < 8; ++j) p[j] *= inv_s;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = p[0];
            int   bi = lane;
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                int idx = j * 32 + lane;
                if (p[j] > bv || (p[j] == bv && idx < bi)) { bv = p[j]; bi = idx; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int   oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_top_v[warp][k] = bv;
                s_top_i[warp][k] = bi;
            }
            if ((bi & 31) == lane) {
                p[bi >> 5] = -1.0f;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n_gpu_u = 0, n_ram_u = 0;
        for (int b = 0; b < B; ++b) {
            float wnorm = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) wnorm += s_top_v[b][k];
            float inv_w = (wnorm > 0.0f) ? (1.0f / wnorm) : 0.125f;

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int e = s_top_i[b][k];
                float wt = s_top_v[b][k] * inv_w;
                if (expert_hits) expert_hits[e] += 1;
                if (exps[e].is_vram || mb == nullptr || cpu_ram_share <= 0.0f) {
                    int u = s_gpu_map[e];
                    if (u < 0) {
                        u = n_gpu_u++;
                        s_gpu_map[e] = u;
                        gpu_list->unique_exp[u] = e;
                        gpu_list->tok_mask[u]   = 0;
                    }
                    gpu_list->tok_mask[u] |= (1u << b);
                    gpu_list->tok_wt[u][b] = wt;
                } else {
                    int u = s_ram_map[e];
                    if (u < 0) {
                        u = n_ram_u++;
                        s_ram_map[e] = u;
                        s_ram_exp[u]  = e;
                        s_ram_mask[u] = 0;
                    }
                    s_ram_mask[u] |= (1u << b);
                    s_ram_wt[u][b] = wt;
                }
            }
        }

        int n_cpu_tasks = 0;
        if (mb != nullptr && n_ram_u > 0 && cpu_ram_share > 0.0f) {
            int n_cpu_u = (int)(n_ram_u * cpu_ram_share + 0.5f);
            if (n_cpu_u < 1) n_cpu_u = 1;
            if (n_cpu_u > n_ram_u) n_cpu_u = n_ram_u;

            for (int u = 0; u < n_cpu_u; ++u) {
                uint32_t mask = s_ram_mask[u];
                for (int b = 0; b < B; ++b) {
                    if ((mask >> b) & 1u) {
                        mb->cpu_exp_ids[n_cpu_tasks] = s_ram_exp[u];
                        mb->cpu_tok_ids[n_cpu_tasks] = b;
                        mb->cpu_weights[n_cpu_tasks] = s_ram_wt[u][b];
                        ++n_cpu_tasks;
                    }
                }
            }
            for (int u = n_cpu_u; u < n_ram_u; ++u) {
                int gu = n_gpu_u++;
                gpu_list->unique_exp[gu] = s_ram_exp[u];
                gpu_list->tok_mask[gu]   = s_ram_mask[u];
                for (int b = 0; b < B; ++b) gpu_list->tok_wt[gu][b] = s_ram_wt[u][b];
            }
        }
        gpu_list->n_unique = n_gpu_u;
        gpu_list->skip_step = (n_cpu_tasks == 0) ? step_id : (step_id ^ 1u);
        s_cpu_tasks = n_cpu_tasks;
    }
    __syncthreads();

    if (s_cpu_tasks > 0) {
        int total_v4 = (B * n_embd) >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(x_in);
        float4*       dst4 = reinterpret_cast<float4*>(mb->x_in);
        for (int i = tid; i < total_v4; i += 256) dst4[i] = src4[i];
        __syncthreads();
        if (tid == 0) {
            mb->layer_idx   = layer_idx;
            mb->batch_size  = B;
            mb->n_cpu_tasks = s_cpu_tasks;
            __threadfence_system();
            __hip_atomic_store(const_cast<uint32_t*>(&mb->gpu_ready), step_id, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

void hip_moe_route_and_dispatch(
    hipStream_t stream,
    const float* router_logits, const float* x_in,
    const ExpertDesc* layer_exps, GpuMoeList* gpu_list,
    float* moe_out_to_zero, HybridMailbox* mailbox,
    uint32_t step_id, const DynamicStepParams* d_dyn, uint32_t layer_off,
    int layer_idx, int B, int n_embd, float cpu_ram_share, uint32_t* expert_hits) {
    k_moe_route_and_dispatch<<<1, 256, 0, stream>>>(
        router_logits, x_in, layer_exps, gpu_list, moe_out_to_zero, mailbox,
        step_id, d_dyn, layer_off, layer_idx, B, n_embd, cpu_ram_share, expert_hits);
}

// ============================================================================
// Strata EXPDEC-inspired LDS q8_1 + RDNA4 sdot4 IQ MoE Decode Kernels
// ============================================================================

// Zero-LDS pre-quantized Q8_1 + RDNA4 sdot4 IQ Prefill MoE loops
template <uint32_t WTYPE, int MAX_B>
__device__ __forceinline__ void d_moe_pf_gu_iq_q8_loop(
    const void* __restrict__ wg_row, const void* __restrict__ wu_row,
    const block_q8_1* __restrict__ x_q8, const int s_tids[MAX_B],
    int mc, int nb, int nb32, int ib32, int l, float ag[MAX_B], float au[MAX_B]) {
    constexpr bool HAS_DELTA = (WTYPE == (uint32_t)GGMLType::IQ1_M || WTYPE == (uint32_t)GGMLType::IQ1_S);
    for (int b = 0; b < nb; ++b) {
        int32_t wg0, wg1, wu0, wu1;
        float scg, dltg, scu, dltu;
        d_decode_iq_lane8(WTYPE, wg_row, b, ib32, l, wg0, wg1, scg, dltg);
        d_decode_iq_lane8(WTYPE, wu_row, b, ib32, l, wu0, wu1, scu, dltu);
        int blk32 = b * 8 + ib32;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < mc) {
                const block_q8_1* xb = x_q8 + (size_t)s_tids[t] * nb32 + blk32;
                int32_t x0, x1;
                memcpy(&x0, xb->qs + l * 8 + 0, 4);
                memcpy(&x1, xb->qs + l * 8 + 4, 4);
                float xd = xb->d;
                int32_t dpg = d_sdot4(wg0, x0, 0);
                dpg = d_sdot4(wg1, x1, dpg);
                int32_t dpu = d_sdot4(wu0, x0, 0);
                dpu = d_sdot4(wu1, x1, dpu);
                if constexpr (HAS_DELTA) {
                    int32_t sy = d_sdot4(0x01010101, x0, 0);
                    sy = d_sdot4(0x01010101, x1, sy);
                    ag[t] = fmaf(scg * xd, (float)dpg + dltg * (float)sy, ag[t]);
                    au[t] = fmaf(scu * xd, (float)dpu + dltu * (float)sy, au[t]);
                } else {
                    ag[t] = fmaf(scg * xd, (float)dpg, ag[t]);
                    au[t] = fmaf(scu * xd, (float)dpu, au[t]);
                }
            }
        }
    }
}

template <uint32_t WTYPE, int MAX_B>
__device__ __forceinline__ void d_moe_pf_down_iq_q8_loop(
    const void* __restrict__ wd_row,
    const block_q8_1* __restrict__ h_q8_base,
    int mc, int nb, int nb32, int ib32, int l, float acc[MAX_B]) {
    constexpr bool HAS_DELTA = (WTYPE == (uint32_t)GGMLType::IQ1_M || WTYPE == (uint32_t)GGMLType::IQ1_S);
    for (int b = 0; b < nb; ++b) {
        int32_t wd0, wd1;
        float scd, dltd;
        d_decode_iq_lane8(WTYPE, wd_row, b, ib32, l, wd0, wd1, scd, dltd);
        int blk32 = b * 8 + ib32;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < mc) {
                const block_q8_1* hb = h_q8_base + (size_t)t * nb32 + blk32;
                int32_t x0, x1;
                memcpy(&x0, hb->qs + l * 8 + 0, 4);
                memcpy(&x1, hb->qs + l * 8 + 4, 4);
                float xd = hb->d;
                int32_t dp = d_sdot4(wd0, x0, 0);
                dp = d_sdot4(wd1, x1, dp);
                if constexpr (HAS_DELTA) {
                    int32_t sy = d_sdot4(0x01010101, x0, 0);
                    sy = d_sdot4(0x01010101, x1, sy);
                    acc[t] = fmaf(scd * xd, (float)dp + dltd * (float)sy, acc[t]);
                } else {
                    acc[t] = fmaf(scd * xd, (float)dp, acc[t]);
                }
            }
        }
    }
}

// Zero-LDS 2-row ILP q8_1 + RDNA4 sdot4 IQ MoE Decode loops (loads x_q8/h_q8 once for 2 rows!)
template <uint32_t WTYPE, int MAX_B>
__device__ __forceinline__ void d_moe_gu_iq_q8_loop_r2(
    const void* __restrict__ wg_row0, const void* __restrict__ wu_row0,
    const void* __restrict__ wg_row1, const void* __restrict__ wu_row1,
    bool has_r1,
    const block_q8_1* __restrict__ x_q8,
    uint32_t mask, int nb, int nb32, int ib32, int l,
    float ag[2][MAX_B], float au[2][MAX_B]) {
    constexpr bool HAS_DELTA = (WTYPE == (uint32_t)GGMLType::IQ1_M || WTYPE == (uint32_t)GGMLType::IQ1_S);
    for (int b = 0; b < nb; ++b) {
        int blk32 = b * 8 + ib32;
        int32_t x0[MAX_B], x1[MAX_B], sy[MAX_B];
        float   xd[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if ((mask >> t) & 1u) {
                const block_q8_1* xb = x_q8 + (size_t)t * nb32 + blk32;
                memcpy(&x0[t], xb->qs + l * 8 + 0, 4);
                memcpy(&x1[t], xb->qs + l * 8 + 4, 4);
                xd[t] = xb->d;
                if constexpr (HAS_DELTA) {
                    int32_t s = d_sdot4(0x01010101, x0[t], 0);
                    sy[t] = d_sdot4(0x01010101, x1[t], s);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 1 && !has_r1) break;
            int32_t wg0, wg1, wu0, wu1;
            float scg, dltg, scu, dltu;
            d_decode_iq_lane8(WTYPE, (r == 0) ? wg_row0 : wg_row1, b, ib32, l, wg0, wg1, scg, dltg);
            d_decode_iq_lane8(WTYPE, (r == 0) ? wu_row0 : wu_row1, b, ib32, l, wu0, wu1, scu, dltu);
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if ((mask >> t) & 1u) {
                    int32_t dpg = d_sdot4(wg0, x0[t], 0);
                    dpg = d_sdot4(wg1, x1[t], dpg);
                    int32_t dpu = d_sdot4(wu0, x0[t], 0);
                    dpu = d_sdot4(wu1, x1[t], dpu);
                    if constexpr (HAS_DELTA) {
                        ag[r][t] = fmaf(scg * xd[t], (float)dpg + dltg * (float)sy[t], ag[r][t]);
                        au[r][t] = fmaf(scu * xd[t], (float)dpu + dltu * (float)sy[t], au[r][t]);
                    } else {
                        ag[r][t] = fmaf(scg * xd[t], (float)dpg, ag[r][t]);
                        au[r][t] = fmaf(scu * xd[t], (float)dpu, au[r][t]);
                    }
                }
            }
        }
    }
}

template <uint32_t WTYPE, int MAX_B>
__device__ __forceinline__ void d_moe_down_iq_q8_loop_r2(
    const void* __restrict__ wd_row0,
    const void* __restrict__ wd_row1,
    bool has_r1,
    const block_q8_1* __restrict__ h_q8_u,
    uint32_t mask, int nb, int nb32, int ib32, int l, float acc[2][MAX_B]) {
    constexpr bool HAS_DELTA = (WTYPE == (uint32_t)GGMLType::IQ1_M || WTYPE == (uint32_t)GGMLType::IQ1_S);
    for (int b = 0; b < nb; ++b) {
        int32_t wd0_0, wd1_0, wd0_1 = 0, wd1_1 = 0;
        float scd0, dltd0, scd1 = 0.0f, dltd1 = 0.0f;
        d_decode_iq_lane8(WTYPE, wd_row0, b, ib32, l, wd0_0, wd1_0, scd0, dltd0);
        if (has_r1) d_decode_iq_lane8(WTYPE, wd_row1, b, ib32, l, wd0_1, wd1_1, scd1, dltd1);
        int blk32 = b * 8 + ib32;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if ((mask >> t) & 1u) {
                const block_q8_1* hb = h_q8_u + (size_t)t * nb32 + blk32;
                int32_t x0, x1;
                memcpy(&x0, hb->qs + l * 8 + 0, 4);
                memcpy(&x1, hb->qs + l * 8 + 4, 4);
                float xd = hb->d;
                int32_t dp0 = d_sdot4(wd0_0, x0, 0);
                dp0 = d_sdot4(wd1_0, x1, dp0);
                int32_t dp1 = has_r1 ? d_sdot4(wd1_1, x1, d_sdot4(wd0_1, x0, 0)) : 0;
                if constexpr (HAS_DELTA) {
                    int32_t sy = d_sdot4(0x01010101, x0, 0);
                    sy = d_sdot4(0x01010101, x1, sy);
                    acc[0][t] = fmaf(scd0 * xd, (float)dp0 + dltd0 * (float)sy, acc[0][t]);
                    if (has_r1) acc[1][t] = fmaf(scd1 * xd, (float)dp1 + dltd1 * (float)sy, acc[1][t]);
                } else {
                    acc[0][t] = fmaf(scd0 * xd, (float)dp0, acc[0][t]);
                    if (has_r1) acc[1][t] = fmaf(scd1 * xd, (float)dp1, acc[1][t]);
                }
            }
        }
    }
}

// GPU MoE Stage 1 (DEDUPLICATED, 2-row ILP, native sudot4 for IQ* & Q4_K & Q5_K!):
// h_scratch layout: [max_u * B, n_ff] indexed as (u * B + t) * n_ff
template <int MAX_B>
__global__ void k_moe_gpu_gate_up_dedup(
    const float* __restrict__ x_in,
    const block_q8_1* __restrict__ x_q8,
    const ExpertDesc* __restrict__ exps,
    const GpuMoeList* __restrict__ gpu_list,
    float* __restrict__ h_scratch,
    int n_embd, int n_ff, int B) {
    int u = blockIdx.y;
    if (u >= gpu_list->n_unique) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_base = (blockIdx.x * 4 + warp) * 2;
    if (row_base >= n_ff) return;
    bool has_r1 = (row_base + 1 < n_ff);

    int e = gpu_list->unique_exp[u];
    uint32_t mask = gpu_list->tok_mask[u];
    const ExpertDesc& ed = exps[e];
    const block_q8_1* x_src = x_q8;

    float ag[2][MAX_B], au[2][MAX_B];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) { ag[r][t] = 0.0f; au[r][t] = 0.0f; }

    if (d_is_iq_type(ed.gu_type)) {
        const int nb   = n_embd >> 8;
        const int nb32 = n_embd >> 5;
        const int ib32 = lane >> 2;
        const int l    = lane & 3;
        size_t r0 = (size_t)row_base * nb;
        size_t r1 = (size_t)(row_base + 1) * nb;
        switch ((GGMLType)ed.gu_type) {
            case GGMLType::IQ3_S:
                d_moe_gu_iq_q8_loop_r2<(uint32_t)GGMLType::IQ3_S, MAX_B>(
                    reinterpret_cast<const block_iq3_s*>(ed.gate_ptr) + r0,
                    reinterpret_cast<const block_iq3_s*>(ed.up_ptr)   + r0,
                    reinterpret_cast<const block_iq3_s*>(ed.gate_ptr) + r1,
                    reinterpret_cast<const block_iq3_s*>(ed.up_ptr)   + r1,
                    has_r1, x_src, mask, nb, nb32, ib32, l, ag, au);
                break;
            case GGMLType::IQ2_S:
                d_moe_gu_iq_q8_loop_r2<(uint32_t)GGMLType::IQ2_S, MAX_B>(
                    reinterpret_cast<const block_iq2_s*>(ed.gate_ptr) + r0,
                    reinterpret_cast<const block_iq2_s*>(ed.up_ptr)   + r0,
                    reinterpret_cast<const block_iq2_s*>(ed.gate_ptr) + r1,
                    reinterpret_cast<const block_iq2_s*>(ed.up_ptr)   + r1,
                    has_r1, x_src, mask, nb, nb32, ib32, l, ag, au);
                break;
            case GGMLType::IQ3_XXS:
                d_moe_gu_iq_q8_loop_r2<(uint32_t)GGMLType::IQ3_XXS, MAX_B>(
                    reinterpret_cast<const block_iq3_xxs*>(ed.gate_ptr) + r0,
                    reinterpret_cast<const block_iq3_xxs*>(ed.up_ptr)   + r0,
                    reinterpret_cast<const block_iq3_xxs*>(ed.gate_ptr) + r1,
                    reinterpret_cast<const block_iq3_xxs*>(ed.up_ptr)   + r1,
                    has_r1, x_src, mask, nb, nb32, ib32, l, ag, au);
                break;
            case GGMLType::IQ2_XS:
                d_moe_gu_iq_q8_loop_r2<(uint32_t)GGMLType::IQ2_XS, MAX_B>(
                    reinterpret_cast<const block_iq2_xs*>(ed.gate_ptr) + r0,
                    reinterpret_cast<const block_iq2_xs*>(ed.up_ptr)   + r0,
                    reinterpret_cast<const block_iq2_xs*>(ed.gate_ptr) + r1,
                    reinterpret_cast<const block_iq2_xs*>(ed.up_ptr)   + r1,
                    has_r1, x_src, mask, nb, nb32, ib32, l, ag, au);
                break;
            case GGMLType::IQ2_XXS:
                d_moe_gu_iq_q8_loop_r2<(uint32_t)GGMLType::IQ2_XXS, MAX_B>(
                    reinterpret_cast<const block_iq2_xxs*>(ed.gate_ptr) + r0,
                    reinterpret_cast<const block_iq2_xxs*>(ed.up_ptr)   + r0,
                    reinterpret_cast<const block_iq2_xxs*>(ed.gate_ptr) + r1,
                    reinterpret_cast<const block_iq2_xxs*>(ed.up_ptr)   + r1,
                    has_r1, x_src, mask, nb, nb32, ib32, l, ag, au);
                break;
            case GGMLType::IQ1_M:
                d_moe_gu_iq_q8_loop_r2<(uint32_t)GGMLType::IQ1_M, MAX_B>(
                    reinterpret_cast<const block_iq1_m*>(ed.gate_ptr) + r0,
                    reinterpret_cast<const block_iq1_m*>(ed.up_ptr)   + r0,
                    reinterpret_cast<const block_iq1_m*>(ed.gate_ptr) + r1,
                    reinterpret_cast<const block_iq1_m*>(ed.up_ptr)   + r1,
                    has_r1, x_src, mask, nb, nb32, ib32, l, ag, au);
                break;
            case GGMLType::IQ1_S:
                d_moe_gu_iq_q8_loop_r2<(uint32_t)GGMLType::IQ1_S, MAX_B>(
                    reinterpret_cast<const block_iq1_s*>(ed.gate_ptr) + r0,
                    reinterpret_cast<const block_iq1_s*>(ed.up_ptr)   + r0,
                    reinterpret_cast<const block_iq1_s*>(ed.gate_ptr) + r1,
                    reinterpret_cast<const block_iq1_s*>(ed.up_ptr)   + r1,
                    has_r1, x_src, mask, nb, nb32, ib32, l, ag, au);
                break;
            default: break;
        }
    } else if (ed.gu_type == (uint32_t)GGMLType::Q4_K || ed.gu_type == (uint32_t)GGMLType::Q5_K) {
        // 128-bit uint4 + native d_udot4 on LDS x_src (8 lanes/super-block, 4 super-blocks/step!)
        const int nb   = n_embd >> 8;
        const int nb32 = n_embd >> 5;
        const int blk_lane = lane >> 3;
        const int sub      = lane & 7;
        const int g        = sub >> 1;
        const int h16      = sub & 1;
        const int sh       = (g & 1) * 16;
        const bool is_q5   = (ed.gu_type == (uint32_t)GGMLType::Q5_K);
        const int shl = 2 * g, shh = 2 * g + 1;

        for (int b = blk_lane; b < nb; b += 4) {
            int b_lo = b * 8 + 2 * g;
            int b_hi = b_lo + 1;
            uint4 xl[MAX_B], xh[MAX_B];
            float xdl[MAX_B], xdh[MAX_B], xsl[MAX_B], xsh[MAX_B];
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if ((mask >> t) & 1u) {
                    const block_q8_1* xlo = x_src + (size_t)t * nb32 + b_lo;
                    const block_q8_1* xhi = x_src + (size_t)t * nb32 + b_hi;
                    memcpy(&xl[t], xlo->qs + h16 * 16, 16);
                    memcpy(&xh[t], xhi->qs + h16 * 16, 16);
                    xdl[t] = xlo->d; xdh[t] = xhi->d;
                    xsl[t] = xlo->s; xsh[t] = xhi->s;
                }
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (r == 1 && !has_r1) break;
                int row = row_base + r;
                auto run_mat = [&](const void* base_ptr, float dst_acc[MAX_B]) {
                    uint4 hdr, qv, qhv;
                    if (is_q5) {
                        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(base_ptr) + (size_t)row * nb + b;
                        hdr = *reinterpret_cast<const uint4*>(blk);
                        qhv = *reinterpret_cast<const uint4*>(blk->qh + h16 * 16);
                        qv  = *reinterpret_cast<const uint4*>(blk->qs + g * 32 + h16 * 16);
                    } else {
                        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(base_ptr) + (size_t)row * nb + b;
                        hdr = *reinterpret_cast<const uint4*>(blk);
                        qv  = *reinterpret_cast<const uint4*>(blk->qs + g * 32 + h16 * 16);
                    }
                    __half2 dh2; memcpy(&dh2, &hdr.x, 4);
                    float2 df2 = __half22float2(dh2);
                    float d = df2.x, dmin = df2.y;
                    uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
                    uint32_t d12, m12;
                    if (g < 2) {
                        d12 = (s0 >> sh) & 0x00003F3Fu;
                        m12 = (s1 >> sh) & 0x00003F3Fu;
                    } else {
                        d12 = ((s2 >> sh) & 0x00000F0Fu) | (((s0 >> (sh + 2)) & 0x00003030u));
                        m12 = ((s2 >> (sh + 4)) & 0x00000F0Fu) | (((s1 >> (sh + 2)) & 0x00003030u));
                    }
                    float d1 = d * (float)(d12 & 0xFFu), d2 = d * (float)((d12 >> 8) & 0xFFu);
                    float mn1 = dmin * (float)(m12 & 0xFFu), mn2 = dmin * (float)((m12 >> 8) & 0xFFu);
                    int32_t wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3;
                    if (is_q5) {
                        wl0 = (int32_t)((qv.x & 0x0F0F0F0Fu) | (((qhv.x >> shl) & 0x01010101u) << 4));
                        wh0 = (int32_t)(((qv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> shh) & 0x01010101u) << 4));
                        wl1 = (int32_t)((qv.y & 0x0F0F0F0Fu) | (((qhv.y >> shl) & 0x01010101u) << 4));
                        wh1 = (int32_t)(((qv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> shh) & 0x01010101u) << 4));
                        wl2 = (int32_t)((qv.z & 0x0F0F0F0Fu) | (((qhv.z >> shl) & 0x01010101u) << 4));
                        wh2 = (int32_t)(((qv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> shh) & 0x01010101u) << 4));
                        wl3 = (int32_t)((qv.w & 0x0F0F0F0Fu) | (((qhv.w >> shl) & 0x01010101u) << 4));
                        wh3 = (int32_t)(((qv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> shh) & 0x01010101u) << 4));
                    } else {
                        wl0 = (int32_t)(qv.x & 0x0F0F0F0Fu); wh0 = (int32_t)((qv.x >> 4) & 0x0F0F0F0Fu);
                        wl1 = (int32_t)(qv.y & 0x0F0F0F0Fu); wh1 = (int32_t)((qv.y >> 4) & 0x0F0F0F0Fu);
                        wl2 = (int32_t)(qv.z & 0x0F0F0F0Fu); wh2 = (int32_t)((qv.z >> 4) & 0x0F0F0F0Fu);
                        wl3 = (int32_t)(qv.w & 0x0F0F0F0Fu); wh3 = (int32_t)((qv.w >> 4) & 0x0F0F0F0Fu);
                    }
                    #pragma unroll
                    for (int t = 0; t < MAX_B; ++t) {
                        if ((mask >> t) & 1u) {
                            int32_t dpl = d_udot4(wl0, (int32_t)xl[t].x, 0);
                            dpl = d_udot4(wl1, (int32_t)xl[t].y, dpl);
                            dpl = d_udot4(wl2, (int32_t)xl[t].z, dpl);
                            dpl = d_udot4(wl3, (int32_t)xl[t].w, dpl);
                            int32_t dph = d_udot4(wh0, (int32_t)xh[t].x, 0);
                            dph = d_udot4(wh1, (int32_t)xh[t].y, dph);
                            dph = d_udot4(wh2, (int32_t)xh[t].z, dph);
                            dph = d_udot4(wh3, (int32_t)xh[t].w, dph);
                            dst_acc[t] = fmaf(d1 * xdl[t], (float)dpl, fmaf(d2 * xdh[t], (float)dph, dst_acc[t]));
                            if (h16 == 0) dst_acc[t] -= fmaf(mn1, xsl[t], mn2 * xsh[t]);
                        }
                    }
                };
                run_mat(ed.gate_ptr, ag[r]);
                run_mat(ed.up_ptr,   au[r]);
            }
        }
    } else if (ed.gu_type == (uint32_t)GGMLType::Q8_0) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 1 && !has_r1) break;
            const block_q8_0* wg = reinterpret_cast<const block_q8_0*>(ed.gate_ptr) + (size_t)(row_base + r) * (n_embd / 32);
            const block_q8_0* wu = reinterpret_cast<const block_q8_0*>(ed.up_ptr)   + (size_t)(row_base + r) * (n_embd / 32);
            dot_row_q8_0<MAX_B>(wg, x_in, n_embd, B, lane, ag[r]);
            dot_row_q8_0<MAX_B>(wu, x_in, n_embd, B, lane, au[r]);
        }
    } else if (ed.gu_type == (uint32_t)GGMLType::Q6_K) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 1 && !has_r1) break;
            const block_q6_K* wg = reinterpret_cast<const block_q6_K*>(ed.gate_ptr) + (size_t)(row_base + r) * (n_embd / 256);
            const block_q6_K* wu = reinterpret_cast<const block_q6_K*>(ed.up_ptr)   + (size_t)(row_base + r) * (n_embd / 256);
            dot_row_q6_k<MAX_B>(wg, x_in, n_embd, B, lane, ag[r]);
            dot_row_q6_k<MAX_B>(wu, x_in, n_embd, B, lane, au[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (r == 1 && !has_r1) break;
        int row = row_base + r;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if ((mask >> t) & 1u) {
                float gv = warp_sum(ag[r][t]);
                float uv = warp_sum(au[r][t]);
                if (lane == 0) {
                    h_scratch[(size_t)(u * B + t) * n_ff + row] = d_silu(gv) * uv;
                }
            }
        }
    }
}

// GPU MoE Stage 2 (DEDUPLICATED, ZERO-LDS 100% CU occupancy, 2-row ILP, native sudot4 for IQ* & Q4_K & Q5_K!)
template <int MAX_B>
__global__ void k_moe_gpu_down_dedup(
    const ExpertDesc* __restrict__ exps,
    const GpuMoeList* __restrict__ gpu_list,
    const float* __restrict__ h_scratch,
    const block_q8_1* __restrict__ h_q8,
    float* __restrict__ moe_out,
    int n_embd, int n_ff, int B) {
    int u = blockIdx.y;
    if (u >= gpu_list->n_unique) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_base = (blockIdx.x * 4 + warp) * 2;
    if (row_base >= n_embd) return;
    bool has_r1 = (row_base + 1 < n_embd);

    int e = gpu_list->unique_exp[u];
    uint32_t mask = gpu_list->tok_mask[u];
    const ExpertDesc& ed = exps[e];
    const float* hu = h_scratch + (size_t)(u * B) * n_ff;
    const int nb32 = n_ff >> 5;
    const block_q8_1* hq_u = h_q8 + (size_t)(u * B) * nb32;

    float acc[2][MAX_B];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    if (d_is_iq_type(ed.down_type)) {
        const int nb   = n_ff >> 8;
        const int ib32 = lane >> 2;
        const int l    = lane & 3;
        size_t r0 = (size_t)row_base * nb;
        size_t r1 = (size_t)(row_base + 1) * nb;
        switch ((GGMLType)ed.down_type) {
            case GGMLType::IQ3_S:
                d_moe_down_iq_q8_loop_r2<(uint32_t)GGMLType::IQ3_S, MAX_B>(
                    reinterpret_cast<const block_iq3_s*>(ed.down_ptr) + r0,
                    reinterpret_cast<const block_iq3_s*>(ed.down_ptr) + r1,
                    has_r1, hq_u, mask, nb, nb32, ib32, l, acc);
                break;
            case GGMLType::IQ2_S:
                d_moe_down_iq_q8_loop_r2<(uint32_t)GGMLType::IQ2_S, MAX_B>(
                    reinterpret_cast<const block_iq2_s*>(ed.down_ptr) + r0,
                    reinterpret_cast<const block_iq2_s*>(ed.down_ptr) + r1,
                    has_r1, hq_u, mask, nb, nb32, ib32, l, acc);
                break;
            case GGMLType::IQ3_XXS:
                d_moe_down_iq_q8_loop_r2<(uint32_t)GGMLType::IQ3_XXS, MAX_B>(
                    reinterpret_cast<const block_iq3_xxs*>(ed.down_ptr) + r0,
                    reinterpret_cast<const block_iq3_xxs*>(ed.down_ptr) + r1,
                    has_r1, hq_u, mask, nb, nb32, ib32, l, acc);
                break;
            case GGMLType::IQ2_XS:
                d_moe_down_iq_q8_loop_r2<(uint32_t)GGMLType::IQ2_XS, MAX_B>(
                    reinterpret_cast<const block_iq2_xs*>(ed.down_ptr) + r0,
                    reinterpret_cast<const block_iq2_xs*>(ed.down_ptr) + r1,
                    has_r1, hq_u, mask, nb, nb32, ib32, l, acc);
                break;
            case GGMLType::IQ2_XXS:
                d_moe_down_iq_q8_loop_r2<(uint32_t)GGMLType::IQ2_XXS, MAX_B>(
                    reinterpret_cast<const block_iq2_xxs*>(ed.down_ptr) + r0,
                    reinterpret_cast<const block_iq2_xxs*>(ed.down_ptr) + r1,
                    has_r1, hq_u, mask, nb, nb32, ib32, l, acc);
                break;
            case GGMLType::IQ1_M:
                d_moe_down_iq_q8_loop_r2<(uint32_t)GGMLType::IQ1_M, MAX_B>(
                    reinterpret_cast<const block_iq1_m*>(ed.down_ptr) + r0,
                    reinterpret_cast<const block_iq1_m*>(ed.down_ptr) + r1,
                    has_r1, hq_u, mask, nb, nb32, ib32, l, acc);
                break;
            case GGMLType::IQ1_S:
                d_moe_down_iq_q8_loop_r2<(uint32_t)GGMLType::IQ1_S, MAX_B>(
                    reinterpret_cast<const block_iq1_s*>(ed.down_ptr) + r0,
                    reinterpret_cast<const block_iq1_s*>(ed.down_ptr) + r1,
                    has_r1, hq_u, mask, nb, nb32, ib32, l, acc);
                break;
            default: break;
        }
    } else if (ed.down_type == (uint32_t)GGMLType::Q4_K || ed.down_type == (uint32_t)GGMLType::Q5_K) {
        const int nb   = n_ff >> 8;
        const int blk_lane = lane >> 4;
        const int sub      = lane & 15;
        const int g        = sub >> 2;
        const int q8       = sub & 3;
        const int sh       = (g & 1) * 16;
        const bool is_q5   = (ed.down_type == (uint32_t)GGMLType::Q5_K);
        const int shl = 2 * g, shh = 2 * g + 1;

        for (int b = blk_lane; b < nb; b += 2) {
            int b_lo = b * 8 + 2 * g;
            int b_hi = b_lo + 1;
            uint2 xl[MAX_B], xh[MAX_B];
            float xdl[MAX_B], xdh[MAX_B], xsl[MAX_B], xsh[MAX_B];
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if ((mask >> t) & 1u) {
                    const block_q8_1* xlo = hq_u + (size_t)t * nb32 + b_lo;
                    const block_q8_1* xhi = hq_u + (size_t)t * nb32 + b_hi;
                    memcpy(&xl[t], xlo->qs + q8 * 8, 8);
                    memcpy(&xh[t], xhi->qs + q8 * 8, 8);
                    xdl[t] = xlo->d; xdh[t] = xhi->d;
                    xsl[t] = xlo->s; xsh[t] = xhi->s;
                }
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (r == 1 && !has_r1) break;
                int row = row_base + r;
                uint4 hdr;
                uint2 qv, qhv;
                if (is_q5) {
                    const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(ed.down_ptr) + (size_t)row * nb + b;
                    hdr = *reinterpret_cast<const uint4*>(blk);
                    memcpy(&qhv, blk->qh + q8 * 8, 8);
                    memcpy(&qv,  blk->qs + g * 32 + q8 * 8, 8);
                } else {
                    const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(ed.down_ptr) + (size_t)row * nb + b;
                    hdr = *reinterpret_cast<const uint4*>(blk);
                    memcpy(&qv,  blk->qs + g * 32 + q8 * 8, 8);
                }
                __half2 dh2; memcpy(&dh2, &hdr.x, 4);
                float2 df2 = __half22float2(dh2);
                float d = df2.x, dmin = df2.y;
                uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
                uint32_t d12, m12;
                if (g < 2) {
                    d12 = (s0 >> sh) & 0x00003F3Fu;
                    m12 = (s1 >> sh) & 0x00003F3Fu;
                } else {
                    d12 = ((s2 >> sh) & 0x00000F0Fu) | (((s0 >> (sh + 2)) & 0x00003030u));
                    m12 = ((s2 >> (sh + 4)) & 0x00000F0Fu) | (((s1 >> (sh + 2)) & 0x00003030u));
                }
                float d1 = d * (float)(d12 & 0xFFu), d2 = d * (float)((d12 >> 8) & 0xFFu);
                float mn1 = dmin * (float)(m12 & 0xFFu), mn2 = dmin * (float)((m12 >> 8) & 0xFFu);
                int32_t wl0, wh0, wl1, wh1;
                if (is_q5) {
                    wl0 = (int32_t)((qv.x & 0x0F0F0F0Fu) | (((qhv.x >> shl) & 0x01010101u) << 4));
                    wh0 = (int32_t)(((qv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> shh) & 0x01010101u) << 4));
                    wl1 = (int32_t)((qv.y & 0x0F0F0F0Fu) | (((qhv.y >> shl) & 0x01010101u) << 4));
                    wh1 = (int32_t)(((qv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> shh) & 0x01010101u) << 4));
                } else {
                    wl0 = (int32_t)(qv.x & 0x0F0F0F0Fu); wh0 = (int32_t)((qv.x >> 4) & 0x0F0F0F0Fu);
                    wl1 = (int32_t)(qv.y & 0x0F0F0F0Fu); wh1 = (int32_t)((qv.y >> 4) & 0x0F0F0F0Fu);
                }
                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if ((mask >> t) & 1u) {
                        int32_t dpl = d_udot4(wl1, (int32_t)xl[t].y, d_udot4(wl0, (int32_t)xl[t].x, 0));
                        int32_t dph = d_udot4(wh1, (int32_t)xh[t].y, d_udot4(wh0, (int32_t)xh[t].x, 0));
                        acc[r][t] = fmaf(d1 * xdl[t], (float)dpl, fmaf(d2 * xdh[t], (float)dph, acc[r][t]));
                        if (q8 == 0) acc[r][t] -= fmaf(mn1, xsl[t], mn2 * xsh[t]);
                    }
                }
            }
        }
    } else if (ed.down_type == (uint32_t)GGMLType::Q6_K) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 1 && !has_r1) break;
            const block_q6_K* wd = reinterpret_cast<const block_q6_K*>(ed.down_ptr) + (size_t)(row_base + r) * (n_ff / 256);
            dot_row_q6_k<MAX_B>(wd, hu, n_ff, B, lane, acc[r]);
        }
    } else if (ed.down_type == (uint32_t)GGMLType::Q8_0) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 1 && !has_r1) break;
            const block_q8_0* wd = reinterpret_cast<const block_q8_0*>(ed.down_ptr) + (size_t)(row_base + r) * (n_ff / 32);
            dot_row_q8_0<MAX_B>(wd, hu, n_ff, B, lane, acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (r == 1 && !has_r1) break;
        int row = row_base + r;
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if ((mask >> t) & 1u) {
                float v = warp_sum(acc[r][t]) * gpu_list->tok_wt[u][t];
                if (lane == 0) {
                    atomicAdd(&moe_out[(size_t)t * n_embd + row], v);
                }
            }
        }
    }
}

void hip_moe_gpu_exec(
    hipStream_t stream,
    const float* x_in, const ExpertDesc* layer_exps, const GpuMoeList* gpu_list,
    float* h_scratch, float* moe_out, int B, int n_embd, int n_ff, bool x_already_q8) {
    int max_u = B * 8;
    int n_xblks = B * (n_embd / 32);
    block_q8_1* x_q8 = ensure_q8_1_buf(n_xblks);
    block_q8_1* h_q8 = ensure_moe_hq_buf((size_t)max_u * B * (n_ff / 32));
    if (!x_already_q8) {
        k_quant_q8_1<<<(n_xblks + 3) / 4, 128, 0, stream>>>(x_in, x_q8, n_xblks);
    }
    dim3 g1((n_ff + 7) / 8, max_u);
    dim3 g2((n_embd + 7) / 8, max_u);
    dim3 gq(max_u, B);
    if (B == 1) {
        k_moe_gpu_gate_up_dedup<1><<<g1, 128, 0, stream>>>(x_in, x_q8, layer_exps, gpu_list, h_scratch, n_embd, n_ff, 1);
        k_quant_moe_h_q8_1<<<gq, 128, 0, stream>>>(h_scratch, gpu_list, h_q8, n_ff, 1);
        k_moe_gpu_down_dedup<1><<<g2, 128, 0, stream>>>(layer_exps, gpu_list, h_scratch, h_q8, moe_out, n_embd, n_ff, 1);
    } else if (B <= 4) {
        k_moe_gpu_gate_up_dedup<4><<<g1, 128, 0, stream>>>(x_in, x_q8, layer_exps, gpu_list, h_scratch, n_embd, n_ff, B);
        k_quant_moe_h_q8_1<<<gq, 128, 0, stream>>>(h_scratch, gpu_list, h_q8, n_ff, B);
        k_moe_gpu_down_dedup<4><<<g2, 128, 0, stream>>>(layer_exps, gpu_list, h_scratch, h_q8, moe_out, n_embd, n_ff, B);
    } else {
        k_moe_gpu_gate_up_dedup<8><<<g1, 128, 0, stream>>>(x_in, x_q8, layer_exps, gpu_list, h_scratch, n_embd, n_ff, B);
        k_quant_moe_h_q8_1<<<gq, 128, 0, stream>>>(h_scratch, gpu_list, h_q8, n_ff, B);
        k_moe_gpu_down_dedup<8><<<g2, 128, 0, stream>>>(layer_exps, gpu_list, h_scratch, h_q8, moe_out, n_embd, n_ff, B);
    }
}

// ============================================================================
// Batched Zero-Sync Prefill VRAM + Zero-Copy MoE (ZERO-LDS pre-quantized q8_1, full CU occupancy!)
// ============================================================================
__global__ void k_quant_pf_h_q8_1(
    const float* __restrict__ h_scratch,
    const PrefillExpertGroup* __restrict__ groups,
    block_q8_1* __restrict__ h_q8,
    int n_ff) {
    int gi = blockIdx.x;
    const PrefillExpertGroup grp = groups[gi];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb32 = n_ff >> 5;
    for (int k = 0; k < grp.count; ++k) {
        int pair_idx = grp.start + k;
        const float* src = h_scratch + (size_t)pair_idx * n_ff;
        block_q8_1*  dst = h_q8      + (size_t)pair_idx * nb32;
        for (int blk = warp; blk < nb32; blk += 4) {
            float v = src[blk * 32 + lane];
            float amax = warp_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(v * id)));
            dst[blk].qs[lane] = (int8_t)q;
            if (lane == 0) {
                dst[blk].d = d;
                dst[blk].s = 0.0f;
            }
        }
    }
}

__global__ void k_moe_prefill_gu(
    const float* __restrict__ x_in,
    const block_q8_1* __restrict__ x_q8,
    const ExpertDesc* __restrict__ exps,
    const PrefillExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ h_scratch, // [total_pairs, n_ff]
    int n_embd, int n_ff) {
    int gi   = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + warp;

    const PrefillExpertGroup grp = groups[gi];
    const ExpertDesc& ed = exps[grp.exp_id];

    __shared__ int s_tids[8];
    const bool is_iq = d_is_iq_type(ed.gu_type);
    const int nb32 = n_embd >> 5;

    for (int m0 = 0; m0 < grp.count; m0 += 8) {
        int mc = min(8, grp.count - m0);
        if (threadIdx.x < mc) s_tids[threadIdx.x] = tok_ids[grp.start + m0 + threadIdx.x];
        __syncthreads();

        if (row < n_ff) {
        float ag[8], au[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) { ag[k] = 0.0f; au[k] = 0.0f; }

        if (is_iq) {
            const int nb = n_embd >> 8;
            const int ib32 = lane >> 2;
            const int l    = lane & 3;
            switch ((GGMLType)ed.gu_type) {
                case GGMLType::IQ3_S:
                    d_moe_pf_gu_iq_q8_loop<(uint32_t)GGMLType::IQ3_S, 8>(
                        reinterpret_cast<const block_iq3_s*>(ed.gate_ptr) + (size_t)row * nb,
                        reinterpret_cast<const block_iq3_s*>(ed.up_ptr)   + (size_t)row * nb,
                        x_q8, s_tids, mc, nb, nb32, ib32, l, ag, au);
                    break;
                case GGMLType::IQ2_S:
                    d_moe_pf_gu_iq_q8_loop<(uint32_t)GGMLType::IQ2_S, 8>(
                        reinterpret_cast<const block_iq2_s*>(ed.gate_ptr) + (size_t)row * nb,
                        reinterpret_cast<const block_iq2_s*>(ed.up_ptr)   + (size_t)row * nb,
                        x_q8, s_tids, mc, nb, nb32, ib32, l, ag, au);
                    break;
                case GGMLType::IQ3_XXS:
                    d_moe_pf_gu_iq_q8_loop<(uint32_t)GGMLType::IQ3_XXS, 8>(
                        reinterpret_cast<const block_iq3_xxs*>(ed.gate_ptr) + (size_t)row * nb,
                        reinterpret_cast<const block_iq3_xxs*>(ed.up_ptr)   + (size_t)row * nb,
                        x_q8, s_tids, mc, nb, nb32, ib32, l, ag, au);
                    break;
                case GGMLType::IQ2_XS:
                    d_moe_pf_gu_iq_q8_loop<(uint32_t)GGMLType::IQ2_XS, 8>(
                        reinterpret_cast<const block_iq2_xs*>(ed.gate_ptr) + (size_t)row * nb,
                        reinterpret_cast<const block_iq2_xs*>(ed.up_ptr)   + (size_t)row * nb,
                        x_q8, s_tids, mc, nb, nb32, ib32, l, ag, au);
                    break;
                case GGMLType::IQ2_XXS:
                    d_moe_pf_gu_iq_q8_loop<(uint32_t)GGMLType::IQ2_XXS, 8>(
                        reinterpret_cast<const block_iq2_xxs*>(ed.gate_ptr) + (size_t)row * nb,
                        reinterpret_cast<const block_iq2_xxs*>(ed.up_ptr)   + (size_t)row * nb,
                        x_q8, s_tids, mc, nb, nb32, ib32, l, ag, au);
                    break;
                case GGMLType::IQ1_M:
                    d_moe_pf_gu_iq_q8_loop<(uint32_t)GGMLType::IQ1_M, 8>(
                        reinterpret_cast<const block_iq1_m*>(ed.gate_ptr) + (size_t)row * nb,
                        reinterpret_cast<const block_iq1_m*>(ed.up_ptr)   + (size_t)row * nb,
                        x_q8, s_tids, mc, nb, nb32, ib32, l, ag, au);
                    break;
                case GGMLType::IQ1_S:
                    d_moe_pf_gu_iq_q8_loop<(uint32_t)GGMLType::IQ1_S, 8>(
                        reinterpret_cast<const block_iq1_s*>(ed.gate_ptr) + (size_t)row * nb,
                        reinterpret_cast<const block_iq1_s*>(ed.up_ptr)   + (size_t)row * nb,
                        x_q8, s_tids, mc, nb, nb32, ib32, l, ag, au);
                    break;
                default: break;
            }
        } else if (ed.gu_type == (uint32_t)GGMLType::Q4_K) {
            const int nb = n_embd / 256;
            const int g = lane >> 3, i = lane & 7;
            const int qs_off = g * 32 + i * 4, col_lo = g * 64 + i * 4, col_hi = g * 64 + 32 + i * 4;
            const block_q4_K* wg = reinterpret_cast<const block_q4_K*>(ed.gate_ptr) + (size_t)row * nb;
            const block_q4_K* wu = reinterpret_cast<const block_q4_K*>(ed.up_ptr)   + (size_t)row * nb;
            for (int b = 0; b < nb; ++b) {
                const block_q4_K* bg = wg + b; const block_q4_K* bu = wu + b;
                float dg = d_fp16_to_fp32(bg->d), dming = d_fp16_to_fp32(bg->dmin);
                float du = d_fp16_to_fp32(bu->d), dminu = d_fp16_to_fp32(bu->dmin);
                uint8_t scg1, mg1, scg2, mg2, scu1, mu1, scu2, mu2;
                d_get_scale_min_k4(2*g, bg->scales, scg1, mg1); d_get_scale_min_k4(2*g+1, bg->scales, scg2, mg2);
                d_get_scale_min_k4(2*g, bu->scales, scu1, mu1); d_get_scale_min_k4(2*g+1, bu->scales, scu2, mu2);
                float dg1 = dg * scg1, mng1 = dming * mg1, dg2 = dg * scg2, mng2 = dming * mg2;
                float du1 = du * scu1, mnu1 = dminu * mu1, du2 = du * scu2, mnu2 = dminu * mu2;
                uint32_t qg = *reinterpret_cast<const uint32_t*>(bg->qs + qs_off);
                uint32_t qu = *reinterpret_cast<const uint32_t*>(bu->qs + qs_off);
                float gl0 = fmaf(dg1, (float)((qg>>0)&0xF), -mng1), gl1 = fmaf(dg1, (float)((qg>>8)&0xF), -mng1);
                float gl2 = fmaf(dg1, (float)((qg>>16)&0xF), -mng1), gl3 = fmaf(dg1, (float)((qg>>24)&0xF), -mng1);
                float gh0 = fmaf(dg2, (float)((qg>>4)&0xF), -mng2), gh1 = fmaf(dg2, (float)((qg>>12)&0xF), -mng2);
                float gh2 = fmaf(dg2, (float)((qg>>20)&0xF), -mng2), gh3 = fmaf(dg2, (float)((qg>>28)&0xF), -mng2);
                float ul0 = fmaf(du1, (float)((qu>>0)&0xF), -mnu1), ul1 = fmaf(du1, (float)((qu>>8)&0xF), -mnu1);
                float ul2 = fmaf(du1, (float)((qu>>16)&0xF), -mnu1), ul3 = fmaf(du1, (float)((qu>>24)&0xF), -mnu1);
                float uh0 = fmaf(du2, (float)((qu>>4)&0xF), -mnu2), uh1 = fmaf(du2, (float)((qu>>12)&0xF), -mnu2);
                float uh2 = fmaf(du2, (float)((qu>>20)&0xF), -mnu2), uh3 = fmaf(du2, (float)((qu>>28)&0xF), -mnu2);
                int base = b * 256;
                for (int k = 0; k < mc; ++k) {
                    const float* xb = x_in + (size_t)s_tids[k] * n_embd + base;
                    float4 xl = *reinterpret_cast<const float4*>(xb + col_lo);
                    float4 xh = *reinterpret_cast<const float4*>(xb + col_hi);
                    ag[k] = fmaf(gl0, xl.x, fmaf(gl1, xl.y, fmaf(gl2, xl.z, fmaf(gl3, xl.w, ag[k]))));
                    ag[k] = fmaf(gh0, xh.x, fmaf(gh1, xh.y, fmaf(gh2, xh.z, fmaf(gh3, xh.w, ag[k]))));
                    au[k] = fmaf(ul0, xl.x, fmaf(ul1, xl.y, fmaf(ul2, xl.z, fmaf(ul3, xl.w, au[k]))));
                    au[k] = fmaf(uh0, xh.x, fmaf(uh1, xh.y, fmaf(uh2, xh.z, fmaf(uh3, xh.w, au[k]))));
                }
            }
        } else if (ed.gu_type == (uint32_t)GGMLType::Q5_K) {
            const int nb = n_embd / 256;
            const int g = lane >> 3, i = lane & 7;
            const int qs_off = g * 32 + i * 4, qh_off = i * 4, col_lo = g * 64 + i * 4, col_hi = g * 64 + 32 + i * 4;
            const uint32_t u1 = 1u << (2*g), u2 = 2u << (2*g);
            const block_q5_K* wg = reinterpret_cast<const block_q5_K*>(ed.gate_ptr) + (size_t)row * nb;
            const block_q5_K* wu = reinterpret_cast<const block_q5_K*>(ed.up_ptr)   + (size_t)row * nb;
            for (int b = 0; b < nb; ++b) {
                const block_q5_K* bg = wg + b; const block_q5_K* bu = wu + b;
                float dg = d_fp16_to_fp32(bg->d), dming = d_fp16_to_fp32(bg->dmin);
                float du = d_fp16_to_fp32(bu->d), dminu = d_fp16_to_fp32(bu->dmin);
                uint8_t scg1, mg1, scg2, mg2, scu1, mu1, scu2, mu2;
                d_get_scale_min_k4(2*g, bg->scales, scg1, mg1); d_get_scale_min_k4(2*g+1, bg->scales, scg2, mg2);
                d_get_scale_min_k4(2*g, bu->scales, scu1, mu1); d_get_scale_min_k4(2*g+1, bu->scales, scu2, mu2);
                float dg1 = dg * scg1, mng1 = dming * mg1, dg2 = dg * scg2, mng2 = dming * mg2;
                float du1 = du * scu1, mnu1 = dminu * mu1, du2 = du * scu2, mnu2 = dminu * mu2;
                uint32_t qg = *reinterpret_cast<const uint32_t*>(bg->qs + qs_off), hbg = *reinterpret_cast<const uint32_t*>(bg->qh + qh_off);
                uint32_t qu = *reinterpret_cast<const uint32_t*>(bu->qs + qs_off), hbu = *reinterpret_cast<const uint32_t*>(bu->qh + qh_off);
                float gl0 = fmaf(dg1, (float)(((qg>>0)&0xF)+(((hbg>>0)&u1)?16:0)), -mng1);
                float gl1 = fmaf(dg1, (float)(((qg>>8)&0xF)+(((hbg>>8)&u1)?16:0)), -mng1);
                float gl2 = fmaf(dg1, (float)(((qg>>16)&0xF)+(((hbg>>16)&u1)?16:0)), -mng1);
                float gl3 = fmaf(dg1, (float)(((qg>>24)&0xF)+(((hbg>>24)&u1)?16:0)), -mng1);
                float gh0 = fmaf(dg2, (float)(((qg>>4)&0xF)+(((hbg>>0)&u2)?16:0)), -mng2);
                float gh1 = fmaf(dg2, (float)(((qg>>12)&0xF)+(((hbg>>8)&u2)?16:0)), -mng2);
                float gh2 = fmaf(dg2, (float)(((qg>>20)&0xF)+(((hbg>>16)&u2)?16:0)), -mng2);
                float gh3 = fmaf(dg2, (float)(((qg>>28)&0xF)+(((hbg>>24)&u2)?16:0)), -mng2);
                float ul0 = fmaf(du1, (float)(((qu>>0)&0xF)+(((hbu>>0)&u1)?16:0)), -mnu1);
                float ul1 = fmaf(du1, (float)(((qu>>8)&0xF)+(((hbu>>8)&u1)?16:0)), -mnu1);
                float ul2 = fmaf(du1, (float)(((qu>>16)&0xF)+(((hbu>>16)&u1)?16:0)), -mnu1);
                float ul3 = fmaf(du1, (float)(((qu>>24)&0xF)+(((hbu>>24)&u1)?16:0)), -mnu1);
                float uh0 = fmaf(du2, (float)(((qu>>4)&0xF)+(((hbu>>0)&u2)?16:0)), -mnu2);
                float uh1 = fmaf(du2, (float)(((qu>>12)&0xF)+(((hbu>>8)&u2)?16:0)), -mnu2);
                float uh2 = fmaf(du2, (float)(((qu>>20)&0xF)+(((hbu>>16)&u2)?16:0)), -mnu2);
                float uh3 = fmaf(du2, (float)(((qu>>28)&0xF)+(((hbu>>24)&u2)?16:0)), -mnu2);
                int base = b * 256;
                for (int k = 0; k < mc; ++k) {
                    const float* xb = x_in + (size_t)s_tids[k] * n_embd + base;
                    float4 xl = *reinterpret_cast<const float4*>(xb + col_lo);
                    float4 xh = *reinterpret_cast<const float4*>(xb + col_hi);
                    ag[k] = fmaf(gl0, xl.x, fmaf(gl1, xl.y, fmaf(gl2, xl.z, fmaf(gl3, xl.w, ag[k]))));
                    ag[k] = fmaf(gh0, xh.x, fmaf(gh1, xh.y, fmaf(gh2, xh.z, fmaf(gh3, xh.w, ag[k]))));
                    au[k] = fmaf(ul0, xl.x, fmaf(ul1, xl.y, fmaf(ul2, xl.z, fmaf(ul3, xl.w, au[k]))));
                    au[k] = fmaf(uh0, xh.x, fmaf(uh1, xh.y, fmaf(uh2, xh.z, fmaf(uh3, xh.w, au[k]))));
                }
            }
        }
        for (int k = 0; k < mc; ++k) {
            float gv = warp_sum(ag[k]), uv = warp_sum(au[k]);
            if (lane == 0) h_scratch[(size_t)(grp.start + m0 + k) * n_ff + row] = d_silu(gv) * uv;
        }
        } // if (row < n_ff)
        __syncthreads();
    }
}

__global__ void k_moe_prefill_down(
    const ExpertDesc* __restrict__ exps,
    const PrefillExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ weights,
    const float* __restrict__ h_scratch,
    const block_q8_1* __restrict__ h_q8,
    float* __restrict__ moe_out,
    int n_embd, int n_ff) {
    int gi   = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + warp;

    const PrefillExpertGroup grp = groups[gi];
    const ExpertDesc& ed = exps[grp.exp_id];

    __shared__ int   s_tids[8];
    __shared__ float s_wts[8];
    const bool is_iq = d_is_iq_type(ed.down_type);
    const int nb32 = n_ff >> 5;

    for (int m0 = 0; m0 < grp.count; m0 += 8) {
        int mc = min(8, grp.count - m0);
        if (threadIdx.x < mc) {
            s_tids[threadIdx.x] = tok_ids[grp.start + m0 + threadIdx.x];
            s_wts[threadIdx.x]  = weights[grp.start + m0 + threadIdx.x];
        }
        __syncthreads();

        const float* hu = h_scratch + (size_t)(grp.start + m0) * n_ff;
        const block_q8_1* hq_base = h_q8 + (size_t)(grp.start + m0) * nb32;

        if (row < n_embd) {
        float acc[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
        if (is_iq) {
            const int nb = n_ff >> 8;
            const int ib32 = lane >> 2;
            const int l    = lane & 3;
            switch ((GGMLType)ed.down_type) {
                case GGMLType::IQ3_S:
                    d_moe_pf_down_iq_q8_loop<(uint32_t)GGMLType::IQ3_S, 8>(
                        reinterpret_cast<const block_iq3_s*>(ed.down_ptr) + (size_t)row * nb,
                        hq_base, mc, nb, nb32, ib32, l, acc);
                    break;
                case GGMLType::IQ2_S:
                    d_moe_pf_down_iq_q8_loop<(uint32_t)GGMLType::IQ2_S, 8>(
                        reinterpret_cast<const block_iq2_s*>(ed.down_ptr) + (size_t)row * nb,
                        hq_base, mc, nb, nb32, ib32, l, acc);
                    break;
                case GGMLType::IQ3_XXS:
                    d_moe_pf_down_iq_q8_loop<(uint32_t)GGMLType::IQ3_XXS, 8>(
                        reinterpret_cast<const block_iq3_xxs*>(ed.down_ptr) + (size_t)row * nb,
                        hq_base, mc, nb, nb32, ib32, l, acc);
                    break;
                case GGMLType::IQ2_XS:
                    d_moe_pf_down_iq_q8_loop<(uint32_t)GGMLType::IQ2_XS, 8>(
                        reinterpret_cast<const block_iq2_xs*>(ed.down_ptr) + (size_t)row * nb,
                        hq_base, mc, nb, nb32, ib32, l, acc);
                    break;
                case GGMLType::IQ2_XXS:
                    d_moe_pf_down_iq_q8_loop<(uint32_t)GGMLType::IQ2_XXS, 8>(
                        reinterpret_cast<const block_iq2_xxs*>(ed.down_ptr) + (size_t)row * nb,
                        hq_base, mc, nb, nb32, ib32, l, acc);
                    break;
                case GGMLType::IQ1_M:
                    d_moe_pf_down_iq_q8_loop<(uint32_t)GGMLType::IQ1_M, 8>(
                        reinterpret_cast<const block_iq1_m*>(ed.down_ptr) + (size_t)row * nb,
                        hq_base, mc, nb, nb32, ib32, l, acc);
                    break;
                case GGMLType::IQ1_S:
                    d_moe_pf_down_iq_q8_loop<(uint32_t)GGMLType::IQ1_S, 8>(
                        reinterpret_cast<const block_iq1_s*>(ed.down_ptr) + (size_t)row * nb,
                        hq_base, mc, nb, nb32, ib32, l, acc);
                    break;
                default: break;
            }
        } else if (ed.down_type == (uint32_t)GGMLType::Q5_K) {
            dot_row_q5_k<8>(reinterpret_cast<const block_q5_K*>(ed.down_ptr) + (size_t)row * (n_ff / 256), hu, n_ff, mc, lane, acc);
        } else if (ed.down_type == (uint32_t)GGMLType::Q6_K) {
            dot_row_q6_k<8>(reinterpret_cast<const block_q6_K*>(ed.down_ptr) + (size_t)row * (n_ff / 256), hu, n_ff, mc, lane, acc);
        } else if (ed.down_type == (uint32_t)GGMLType::Q4_K) {
            dot_row_q4_k<8>(reinterpret_cast<const block_q4_K*>(ed.down_ptr) + (size_t)row * (n_ff / 256), hu, n_ff, mc, lane, acc);
        }
        for (int k = 0; k < mc; ++k) {
            float v = warp_sum(acc[k]) * s_wts[k];
            if (lane == 0) atomicAdd(&moe_out[(size_t)s_tids[k] * n_embd + row], v);
        }
        } // if (row < n_embd)
        __syncthreads();
    }
}

void hip_moe_prefill_vram(
    hipStream_t stream,
    const float* x_in, const ExpertDesc* layer_exps,
    const PrefillExpertGroup* d_groups, const int32_t* d_tok_ids, const float* d_weights,
    int n_groups, int total_pairs, float* h_scratch, float* moe_out,
    int B, int n_embd, int n_ff, bool zero_out) {
    if (zero_out) HIP_CHECK(hipMemsetAsync(moe_out, 0, (size_t)B * n_embd * sizeof(float), stream));
    if (n_groups <= 0 || total_pairs <= 0) return;
    int n_xblks = B * (n_embd / 32);
    block_q8_1* x_q8 = ensure_q8_1_buf((size_t)n_xblks);
    k_quant_q8_1<<<(n_xblks + 3) / 4, 128, 0, stream>>>(x_in, x_q8, n_xblks);
    block_q8_1* h_q8 = ensure_moe_hq_buf((size_t)total_pairs * (n_ff / 32));
    dim3 g1((n_ff + 3) / 4, n_groups);
    dim3 g2((n_embd + 3) / 4, n_groups);
    k_moe_prefill_gu<<<g1, 128, 0, stream>>>(x_in, x_q8, layer_exps, d_groups, d_tok_ids, h_scratch, n_embd, n_ff);
    k_quant_pf_h_q8_1<<<n_groups, 128, 0, stream>>>(h_scratch, d_groups, h_q8, n_ff);
    k_moe_prefill_down<<<g2, 128, 0, stream>>>(layer_exps, d_groups, d_tok_ids, d_weights, h_scratch, h_q8, moe_out, n_embd, n_ff);
}

__global__ void k_gather_f32_to_f16(const float* __restrict__ x_in, const int32_t* __restrict__ tids,
                                    __half* __restrict__ x_out, int count, int n_embd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = count * n_embd;
    if (idx >= total) return;
    int k = idx / n_embd;
    int d = idx - k * n_embd;
    x_out[idx] = __float2half(x_in[(size_t)tids[k] * n_embd + d]);
}

__global__ void k_gu_silu_to_f16(const float* __restrict__ gu_f32, __half* __restrict__ h_f16,
                                 int count, int n_ff) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = count * n_ff;
    if (idx >= total) return;
    int k = idx / n_ff;
    int r = idx - k * n_ff;
    // gu_f32 is column-major [2*n_ff, count] -> col k has gate[0..n_ff-1] and up[n_ff..2*n_ff-1]
    float g = gu_f32[(size_t)k * (2 * n_ff) + r];
    float u = gu_f32[(size_t)k * (2 * n_ff) + n_ff + r];
    h_f16[idx] = __float2half(d_silu(g) * u);
}

__global__ void k_scatter_weighted_add(const float* __restrict__ y_in, const int32_t* __restrict__ tids,
                                       const float* __restrict__ wts, float* __restrict__ moe_out,
                                       int count, int n_embd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = count * n_embd;
    if (idx >= total) return;
    int k = idx / n_embd;
    int d = idx - k * n_embd;
    // Within a single expert, all tids[k] are strictly distinct -> non-atomic accumulation is race-free!
    moe_out[(size_t)tids[k] * n_embd + d] += wts[k] * y_in[idx];
}

static inline void launch_dequant_to_f16(hipStream_t stream, const void* W, uint32_t wtype,
                                         __half* dst, int M, int K) {
    switch ((GGMLType)wtype) {
        case GGMLType::Q4_K: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_q4_k_to_f16<<<nb, 32, 0, stream>>>(reinterpret_cast<const block_q4_K*>(W), dst, nb);
            break;
        }
        case GGMLType::Q5_K: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_q5_k_to_f16<<<nb, 32, 0, stream>>>(reinterpret_cast<const block_q5_K*>(W), dst, nb);
            break;
        }
        case GGMLType::Q6_K: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_q6_k_to_f16<<<nb, 32, 0, stream>>>(reinterpret_cast<const block_q6_K*>(W), dst, nb);
            break;
        }
        case GGMLType::Q8_0: {
            size_t nb = (size_t)M * (K / 32);
            k_dequant_q8_0_to_f16<<<(nb * 32 + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const block_q8_0*>(W), dst, nb);
            break;
        }
        case GGMLType::IQ3_S: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_iq_to_f16<(uint32_t)GGMLType::IQ3_S><<<(nb + 3) / 4, 128, 0, stream>>>(W, dst, nb);
            break;
        }
        case GGMLType::IQ3_XXS: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_iq_to_f16<(uint32_t)GGMLType::IQ3_XXS><<<(nb + 3) / 4, 128, 0, stream>>>(W, dst, nb);
            break;
        }
        case GGMLType::IQ2_S: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_iq_to_f16<(uint32_t)GGMLType::IQ2_S><<<(nb + 3) / 4, 128, 0, stream>>>(W, dst, nb);
            break;
        }
        case GGMLType::IQ2_XS: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_iq_to_f16<(uint32_t)GGMLType::IQ2_XS><<<(nb + 3) / 4, 128, 0, stream>>>(W, dst, nb);
            break;
        }
        case GGMLType::IQ2_XXS: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_iq_to_f16<(uint32_t)GGMLType::IQ2_XXS><<<(nb + 3) / 4, 128, 0, stream>>>(W, dst, nb);
            break;
        }
        case GGMLType::IQ1_M: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_iq_to_f16<(uint32_t)GGMLType::IQ1_M><<<(nb + 3) / 4, 128, 0, stream>>>(W, dst, nb);
            break;
        }
        case GGMLType::IQ1_S: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_iq_to_f16<(uint32_t)GGMLType::IQ1_S><<<(nb + 3) / 4, 128, 0, stream>>>(W, dst, nb);
            break;
        }
        case GGMLType::IQ4_XS: {
            size_t nb = (size_t)M * (K / 256);
            k_dequant_iq_to_f16<(uint32_t)GGMLType::IQ4_XS><<<(nb + 3) / 4, 128, 0, stream>>>(W, dst, nb);
            break;
        }
        default: std::abort();
    }
}

void hip_moe_prefill_gemm_expert(
    rocblas_handle rb, hipStream_t stream,
    const float* x_in, const ExpertDesc& ed,
    const int32_t* d_tok_ids_slice, const float* d_weights_slice,
    int count, float* moe_out,
    void* scratch_buf, size_t scratch_bytes,
    int n_embd, int n_ff) {
    (void)scratch_bytes;
    // Scratch layout (all 256-byte aligned, fits in ~14.5 MiB out of 64 MiB):
    // [0] w_gu_f16  : [2 * n_ff * n_embd] fp16 (4 MiB)
    // [1] x_f16     : [count * n_embd] fp16 (<= 2 MiB)
    // [2] gu_f32    : [count * 2 * n_ff] fp32 (<= 2 MiB)
    // [3] h_f16     : [count * n_ff] fp16 (<= 0.5 MiB)
    // [4] y_f32     : [count * n_embd] fp32 (<= 4 MiB)
    // Note: w_down_f16 reuses w_gu_f16 (2 MiB <= 4 MiB)!
    uint8_t* p = reinterpret_cast<uint8_t*>(scratch_buf);
    auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };

    size_t sz_wgu = align256((size_t)(2 * n_ff) * n_embd * sizeof(__half));
    size_t sz_x   = align256((size_t)count * n_embd * sizeof(__half));
    size_t sz_gu  = align256((size_t)count * (2 * n_ff) * sizeof(float));
    size_t sz_h   = align256((size_t)count * n_ff * sizeof(__half));

    __half* w_gu_f16   = reinterpret_cast<__half*>(p); p += sz_wgu;
    __half* x_f16      = reinterpret_cast<__half*>(p); p += sz_x;
    float*  gu_f32     = reinterpret_cast<float*>(p);  p += sz_gu;
    __half* h_f16      = reinterpret_cast<__half*>(p); p += sz_h;
    float*  y_f32      = reinterpret_cast<float*>(p);
    __half* w_down_f16 = w_gu_f16;

    // 1. Gather x_in -> FP16
    int nx = count * n_embd;
    k_gather_f32_to_f16<<<(nx + 255) / 256, 256, 0, stream>>>(x_in, d_tok_ids_slice, x_f16, count, n_embd);

    // 2. Dequant gate + up STRICTLY ONCE into contiguous [2*n_ff, n_embd] FP16
    launch_dequant_to_f16(stream, ed.gate_ptr, ed.gu_type, w_gu_f16, n_ff, n_embd);
    launch_dequant_to_f16(stream, ed.up_ptr,   ed.gu_type, w_gu_f16 + (size_t)n_ff * n_embd, n_ff, n_embd);

    // 3. Single rocBLAS FP16 GEMM for BOTH gate and up: gu(2*n_ff x count) = W_gu^T * X
    ROCBLAS_CHECK(rocblas_set_stream(rb, stream));
    const float alpha = 1.0f, beta = 0.0f;
    ROCBLAS_CHECK(rocblas_gemm_ex(
        rb, rocblas_operation_transpose, rocblas_operation_none,
        2 * n_ff, count, n_embd,
        &alpha,
        w_gu_f16, rocblas_datatype_f16_r, n_embd,
        x_f16,    rocblas_datatype_f16_r, n_embd,
        &beta,
        gu_f32,   rocblas_datatype_f32_r, 2 * n_ff,
        gu_f32,   rocblas_datatype_f32_r, 2 * n_ff,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));

    // 4. SiLU(gate) * up -> FP16
    int nh = count * n_ff;
    k_gu_silu_to_f16<<<(nh + 255) / 256, 256, 0, stream>>>(gu_f32, h_f16, count, n_ff);

    // 5. Dequant down STRICTLY ONCE into [n_embd, n_ff] FP16
    launch_dequant_to_f16(stream, ed.down_ptr, ed.down_type, w_down_f16, n_embd, n_ff);

    // 6. Single rocBLAS FP16 GEMM for down: Y(n_embd x count) = W_down^T * H
    ROCBLAS_CHECK(rocblas_gemm_ex(
        rb, rocblas_operation_transpose, rocblas_operation_none,
        n_embd, count, n_ff,
        &alpha,
        w_down_f16, rocblas_datatype_f16_r, n_ff,
        h_f16,      rocblas_datatype_f16_r, n_ff,
        &beta,
        y_f32,      rocblas_datatype_f32_r, n_embd,
        y_f32,      rocblas_datatype_f32_r, n_embd,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));

    // 7. Weighted scatter-add into moe_out
    k_scatter_weighted_add<<<(nx + 255) / 256, 256, 0, stream>>>(
        y_f32, d_tok_ids_slice, d_weights_slice, moe_out, count, n_embd);
}

__global__ void k_shexp_silu_mul(const float* __restrict__ gate, const float* __restrict__ up,
                                 float* __restrict__ h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = d_silu(gate[i]) * up[i];
}

void hip_shexp_silu_mul(hipStream_t stream, const float* gate, const float* up, float* h, int n) {
    k_shexp_silu_mul<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, h, n);
}

__global__ void k_shexp_gate_apply(float* __restrict__ shexp_out, const float* __restrict__ gate_scalar,
                                   int n_embd, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * n_embd) return;
    int b = idx / n_embd;
    shexp_out[idx] *= d_sigmoid(gate_scalar[b]);
}

void hip_shexp_gate_apply(hipStream_t stream, float* shexp_out, const float* gate_scalar, int n_embd, int B) {
    int total = B * n_embd;
    k_shexp_gate_apply<<<(total + 255) / 256, 256, 0, stream>>>(shexp_out, gate_scalar, n_embd, B);
}

// Fused Shared Expert Launch 1: gate + up + silu_mul (RDNA4 sudot4 for Q8_0 using pre-quantized x_q8!) + gate_inp_f32 scalar
template <int MAX_B>
__global__ void k_shexp_fused_gu(
    const float* __restrict__ x_in,
    const block_q8_1* __restrict__ x_q8,
    const void* __restrict__ w_gate, uint32_t gate_type,
    const void* __restrict__ w_up,   uint32_t up_type,
    const float* __restrict__ w_gate_inp,
    float* __restrict__ h_buf,
    float* __restrict__ gate_scalar,
    int n_embd, int n_ff, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + warp;

    if (blockIdx.x == (n_ff + 3) / 4) {
        if (warp != 0) return;
        float acc[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[t] = 0.0f;
        dot_row_f32<MAX_B>(w_gate_inp, x_in, n_embd, B, lane, acc);
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                float v = warp_sum(acc[t]);
                if (lane == 0) gate_scalar[t] = d_sigmoid(v);
            }
        }
        return;
    }

    if (row >= n_ff) return;
    float ag[MAX_B], au[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    if (gate_type == (uint32_t)GGMLType::Q8_0 && up_type == (uint32_t)GGMLType::Q8_0) {
        const int nb = n_embd >> 5;
        const int blk_in_step = lane >> 1; // 0..15 (16 blocks/step, 128-bit uint4!)
        const int h16 = lane & 1;
        const block_q8_0* wg = reinterpret_cast<const block_q8_0*>(w_gate) + (size_t)row * nb;
        const block_q8_0* wu = reinterpret_cast<const block_q8_0*>(w_up)   + (size_t)row * nb;
        for (int b = blk_in_step; b < nb; b += 16) {
            float dg = d_fp16_to_fp32(wg[b].d);
            float du = d_fp16_to_fp32(wu[b].d);
            uint4 wgv, wuv;
            memcpy(&wgv, wg[b].qs + h16 * 16, 16);
            memcpy(&wuv, wu[b].qs + h16 * 16, 16);
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    const block_q8_1* xb = x_q8 + (size_t)t * nb + b;
                    uint4 xv;
                    memcpy(&xv, xb->qs + h16 * 16, 16);
                    float xd = xb->d;
                    int32_t dpg = d_sdot4((int32_t)wgv.x, (int32_t)xv.x, 0);
                    dpg = d_sdot4((int32_t)wgv.y, (int32_t)xv.y, dpg);
                    dpg = d_sdot4((int32_t)wgv.z, (int32_t)xv.z, dpg);
                    dpg = d_sdot4((int32_t)wgv.w, (int32_t)xv.w, dpg);
                    int32_t dpu = d_sdot4((int32_t)wuv.x, (int32_t)xv.x, 0);
                    dpu = d_sdot4((int32_t)wuv.y, (int32_t)xv.y, dpu);
                    dpu = d_sdot4((int32_t)wuv.z, (int32_t)xv.z, dpu);
                    dpu = d_sdot4((int32_t)wuv.w, (int32_t)xv.w, dpu);
                    ag[t] = fmaf(dg * xd, (float)dpg, ag[t]);
                    au[t] = fmaf(du * xd, (float)dpu, au[t]);
                }
            }
        }
    } else {
        if (gate_type == (uint32_t)GGMLType::Q4_K)
            dot_row_q4_k<MAX_B>(reinterpret_cast<const block_q4_K*>(w_gate) + (size_t)row * (n_embd / 256), x_in, n_embd, B, lane, ag);
        else if (gate_type == (uint32_t)GGMLType::Q5_K)
            dot_row_q5_k<MAX_B>(reinterpret_cast<const block_q5_K*>(w_gate) + (size_t)row * (n_embd / 256), x_in, n_embd, B, lane, ag);
        else if (gate_type == (uint32_t)GGMLType::Q6_K)
            dot_row_q6_k<MAX_B>(reinterpret_cast<const block_q6_K*>(w_gate) + (size_t)row * (n_embd / 256), x_in, n_embd, B, lane, ag);
        else
            dot_row_q8_0<MAX_B>(reinterpret_cast<const block_q8_0*>(w_gate) + (size_t)row * (n_embd / 32), x_in, n_embd, B, lane, ag);

        if (up_type == (uint32_t)GGMLType::Q4_K)
            dot_row_q4_k<MAX_B>(reinterpret_cast<const block_q4_K*>(w_up) + (size_t)row * (n_embd / 256), x_in, n_embd, B, lane, au);
        else if (up_type == (uint32_t)GGMLType::Q5_K)
            dot_row_q5_k<MAX_B>(reinterpret_cast<const block_q5_K*>(w_up) + (size_t)row * (n_embd / 256), x_in, n_embd, B, lane, au);
        else if (up_type == (uint32_t)GGMLType::Q6_K)
            dot_row_q6_k<MAX_B>(reinterpret_cast<const block_q6_K*>(w_up) + (size_t)row * (n_embd / 256), x_in, n_embd, B, lane, au);
        else
            dot_row_q8_0<MAX_B>(reinterpret_cast<const block_q8_0*>(w_up) + (size_t)row * (n_embd / 32), x_in, n_embd, B, lane, au);
    }

    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float gv = warp_sum(ag[t]);
            float uv = warp_sum(au[t]);
            if (lane == 0) h_buf[(size_t)t * n_ff + row] = d_silu(gv) * uv;
        }
    }
}

// Fused Shared Expert Launch 2: down * gate_scalar -> shexp_out (supports Q8_0, Q4_K, Q5_K, Q6_K)
template <int MAX_B>
__global__ void k_shexp_fused_down(
    const float* __restrict__ h_buf,
    const void* __restrict__ w_down, uint32_t down_type,
    const float* __restrict__ gate_scalar,
    float* __restrict__ shexp_out,
    int n_embd, int n_ff, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + warp;
    if (row >= n_embd) return;

    float acc[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) acc[t] = 0.0f;
    if (down_type == (uint32_t)GGMLType::Q8_0)
        dot_row_q8_0<MAX_B>(reinterpret_cast<const block_q8_0*>(w_down) + (size_t)row * (n_ff / 32), h_buf, n_ff, B, lane, acc);
    else if (down_type == (uint32_t)GGMLType::Q4_K)
        dot_row_q4_k<MAX_B>(reinterpret_cast<const block_q4_K*>(w_down) + (size_t)row * (n_ff / 256), h_buf, n_ff, B, lane, acc);
    else if (down_type == (uint32_t)GGMLType::Q5_K)
        dot_row_q5_k<MAX_B>(reinterpret_cast<const block_q5_K*>(w_down) + (size_t)row * (n_ff / 256), h_buf, n_ff, B, lane, acc);
    else if (down_type == (uint32_t)GGMLType::Q6_K)
        dot_row_q6_k<MAX_B>(reinterpret_cast<const block_q6_K*>(w_down) + (size_t)row * (n_ff / 256), h_buf, n_ff, B, lane, acc);

    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float v = warp_sum(acc[t]);
            if (lane == 0) shexp_out[(size_t)t * n_embd + row] = v * gate_scalar[t];
        }
    }
}

// Fast LDS-quantized Q8_0 Shared Expert Launch 2 (128-bit sudot4 + R=2 rows/warp, zero extra quant launch!)
template <int MAX_B, int R>
__global__ void k_shexp_fused_down_q8_lds(
    const float* __restrict__ h_buf,
    const block_q8_0* __restrict__ w_down,
    const float* __restrict__ gate_scalar,
    float* __restrict__ shexp_out,
    int n_embd, int n_ff, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 4 + warp) * R;
    const int nb = n_ff >> 5; // 16 for n_ff=512

    __shared__ block_q8_1 sH[MAX_B][16];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            for (int blk = warp; blk < nb; blk += 4) {
                float v = h_buf[(size_t)t * n_ff + blk * 32 + lane];
                float amax = warp_max(fabsf(v));
                float d = amax * (1.0f / 127.0f);
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = max(-127, min(127, __float2int_rn(v * id)));
                sH[t][blk].qs[lane] = (int8_t)q;
                if (lane == 0) sH[t][blk].d = d;
            }
        }
    }
    __syncthreads();
    if (row_base >= n_embd) return;

    const int blk_lane = lane >> 1; // 0..15
    const int h16      = lane & 1;  // 0 or 1
    float acc[R][MAX_B];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) acc[r][t] = 0.0f;

    for (int b = blk_lane; b < nb; b += 16) {
        uint4 xv[MAX_B];
        float xd[MAX_B];
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                memcpy(&xv[t], sH[t][b].qs + h16 * 16, 16);
                xd[t] = sH[t][b].d;
            }
        }
        uint4 wv[R];
        float wd[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < n_embd) {
                const block_q8_0* wb = w_down + (size_t)row * nb + b;
                wd[r] = d_fp16_to_fp32(wb->d);
                memcpy(&wv[r], wb->qs + h16 * 16, 16);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int row = row_base + r;
            if (row < n_embd) {
                #pragma unroll
                for (int t = 0; t < MAX_B; ++t) {
                    if (t < B) {
                        int32_t dp = d_sdot4((int32_t)wv[r].x, (int32_t)xv[t].x, 0);
                        dp = d_sdot4((int32_t)wv[r].y, (int32_t)xv[t].y, dp);
                        dp = d_sdot4((int32_t)wv[r].z, (int32_t)xv[t].z, dp);
                        dp = d_sdot4((int32_t)wv[r].w, (int32_t)xv[t].w, dp);
                        acc[r][t] = fmaf(wd[r] * xd[t], (float)dp, acc[r][t]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int row = row_base + r;
        if (row < n_embd) {
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (t < B) {
                    float v = warp_sum(acc[r][t]);
                    if (lane == 0) shexp_out[(size_t)t * n_embd + row] = v * gate_scalar[t];
                }
            }
        }
    }
}

void hip_shexp_fused(
    hipStream_t stream,
    const float* x_in,
    const void* w_gate, GGMLType gate_type,
    const void* w_up,   GGMLType up_type,
    const void* w_down, GGMLType down_type,
    const float* w_gate_inp_f32,
    float* h_buf, float* gate_scalar_buf, float* shexp_out,
    int n_embd, int n_ff, int B) {
    int g1 = (n_ff + 3) / 4 + 1;
    uint32_t gt = (uint32_t)gate_type, ut = (uint32_t)up_type, dt = (uint32_t)down_type;
    // Reuse g_q8_1_buf (already quantized by hip_moe_gpu_exec on the exact same x_in!)
    block_q8_1* x_q8 = ensure_q8_1_buf((size_t)B * (n_embd / 32));
    bool fast_q8_down = (down_type == GGMLType::Q8_0 && n_ff <= 512 && (n_ff & 31) == 0);
    int g2_fast = (n_embd + 7) / 8;
    int g2      = (n_embd + 3) / 4;
    if (B == 1) {
        k_shexp_fused_gu<1><<<g1, 128, 0, stream>>>(x_in, x_q8, w_gate, gt, w_up, ut, w_gate_inp_f32, h_buf, gate_scalar_buf, n_embd, n_ff, 1);
        if (fast_q8_down) k_shexp_fused_down_q8_lds<1, 2><<<g2_fast, 128, 0, stream>>>(h_buf, (const block_q8_0*)w_down, gate_scalar_buf, shexp_out, n_embd, n_ff, 1);
        else              k_shexp_fused_down<1><<<g2, 128, 0, stream>>>(h_buf, w_down, dt, gate_scalar_buf, shexp_out, n_embd, n_ff, 1);
    } else if (B <= 4) {
        k_shexp_fused_gu<4><<<g1, 128, 0, stream>>>(x_in, x_q8, w_gate, gt, w_up, ut, w_gate_inp_f32, h_buf, gate_scalar_buf, n_embd, n_ff, B);
        if (fast_q8_down) k_shexp_fused_down_q8_lds<4, 2><<<g2_fast, 128, 0, stream>>>(h_buf, (const block_q8_0*)w_down, gate_scalar_buf, shexp_out, n_embd, n_ff, B);
        else              k_shexp_fused_down<4><<<g2, 128, 0, stream>>>(h_buf, w_down, dt, gate_scalar_buf, shexp_out, n_embd, n_ff, B);
    } else {
        k_shexp_fused_gu<8><<<g1, 128, 0, stream>>>(x_in, x_q8, w_gate, gt, w_up, ut, w_gate_inp_f32, h_buf, gate_scalar_buf, n_embd, n_ff, B);
        if (fast_q8_down) k_shexp_fused_down_q8_lds<8, 2><<<g2_fast, 128, 0, stream>>>(h_buf, (const block_q8_0*)w_down, gate_scalar_buf, shexp_out, n_embd, n_ff, B);
        else              k_shexp_fused_down<8><<<g2, 128, 0, stream>>>(h_buf, w_down, dt, gate_scalar_buf, shexp_out, n_embd, n_ff, B);
    }
}

// ============================================================================
// MTP Helpers & Argmax
// ============================================================================

__global__ void k_mtp_prep_eh(
    const float* __restrict__ tok_embd, // [B, 2048]
    const float* __restrict__ h_state,  // [B, 4, 2048]
    const float* __restrict__ enorm_w,  // [2048]
    const float* __restrict__ hnorm_w,  // [4, 2048]
    float* __restrict__ eh_concat,      // [B, 4, 4096]
    int n_embd, int hc, float eps) {
    // 1 block (256 threads) per (token b, stream c)
    int sc = blockIdx.x;
    int b  = sc / hc;
    int c  = sc % hc;

    const float* e_in = tok_embd + (size_t)b * n_embd;
    const float* h_in = h_state  + ((size_t)b * hc + c) * n_embd;
    const float* hw   = hnorm_w  + (size_t)c * n_embd;
    float* out        = eh_concat + ((size_t)b * hc + c) * (2 * n_embd);

    __shared__ float smem[16];
    float ss_e = 0.0f, ss_h = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        ss_e += e_in[i] * e_in[i];
        ss_h += h_in[i] * h_in[i];
    }
    ss_e = warp_sum(ss_e);
    ss_h = warp_sum(ss_h);
    if ((threadIdx.x & 31) == 0) {
        smem[threadIdx.x >> 5]     = ss_e;
        smem[8 + (threadIdx.x >> 5)] = ss_h;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float te = 0.0f, th = 0.0f;
        for (int w = 0; w < 8; ++w) { te += smem[w]; th += smem[8 + w]; }
        smem[0] = rsqrtf(te / (float)n_embd + eps);
        smem[1] = rsqrtf(th / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_e = smem[0], inv_h = smem[1];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        out[i]          = e_in[i] * inv_e * enorm_w[i];
        out[n_embd + i] = h_in[i] * inv_h * hw[i];
    }
}

void hip_mtp_prep_eh(
    hipStream_t stream,
    const float* tok_embd, const float* h_state,
    const float* enorm_w, const float* hnorm_w,
    float* eh_concat, int n_embd, int hc, int B, float eps) {
    k_mtp_prep_eh<<<B * hc, 256, 0, stream>>>(tok_embd, h_state, enorm_w, hnorm_w, eh_concat, n_embd, hc, eps);
}

// Fast 2-stage 32-chunk parallel GPU argmax (+ single-pass online softmax max_prob): ~240us -> ~15us!
static constexpr int ARGMAX_N_CHUNKS = 32;
struct ArgmaxPartial {
    float   max_val;
    float   sum_exp;
    int32_t max_idx;
    int32_t pad;
};
static ArgmaxPartial* g_argmax_partial_buf = nullptr;
static size_t         g_argmax_partial_cap = 0;

static inline ArgmaxPartial* ensure_argmax_partial_buf(size_t n) {
    if (n > g_argmax_partial_cap) {
        if (g_argmax_partial_buf) (void)hipFree(g_argmax_partial_buf);
        g_argmax_partial_cap = std::max<size_t>(n, (size_t)8 * ARGMAX_N_CHUNKS);
        HIP_CHECK(hipMalloc(&g_argmax_partial_buf, g_argmax_partial_cap * sizeof(ArgmaxPartial)));
    }
    return g_argmax_partial_buf;
}

template <bool WANT_PROB>
__global__ void k_argmax_stage1(const float* __restrict__ logits, ArgmaxPartial* __restrict__ partial, int vocab_size) {
    int chunk = blockIdx.x;
    int b     = blockIdx.y;
    int chunk_sz = (vocab_size + ARGMAX_N_CHUNKS - 1) / ARGMAX_N_CHUNKS;
    int start = chunk * chunk_sz;
    int end   = min(vocab_size, start + chunk_sz);

    const float* row = logits + (size_t)b * vocab_size;
    float best_v = -1e30f;
    int   best_i = start;
    float sum_e  = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += 256) {
        float v = row[i];
        if constexpr (WANT_PROB) {
            if (v > best_v) {
                if (best_v > -1e29f) sum_e *= __expf(best_v - v);
                best_v = v;
                best_i = i;
                sum_e += 1.0f;
            } else {
                sum_e += __expf(v - best_v);
            }
        } else {
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    float wbv = best_v;
    int   wbi = best_i;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(wbv, off, 32);
        int   oi = __shfl_xor(wbi, off, 32);
        if (ov > wbv || (ov == wbv && oi < wbi)) { wbv = ov; wbi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    __shared__ float s_cmax;
    __shared__ int   s_cidx;
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = wbv;
        si[threadIdx.x >> 5] = wbi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int bi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        s_cmax = bv;
        s_cidx = bi;
    }
    if constexpr (!WANT_PROB) {
        if (threadIdx.x == 0) {
            partial[b * ARGMAX_N_CHUNKS + chunk] = {s_cmax, 0.0f, s_cidx, 0};
        }
        return;
    }
    __syncthreads();
    float cmax = s_cmax;
    float se = (best_v > -1e29f) ? (sum_e * __expf(best_v - cmax)) : 0.0f;
    se = warp_sum(se);
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = se;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sv[w];
        partial[b * ARGMAX_N_CHUNKS + chunk] = {cmax, tot, s_cidx, 0};
    }
}

template <bool WANT_PROB>
__global__ void k_argmax_stage2(const ArgmaxPartial* __restrict__ partial, int32_t* __restrict__ out_idx,
                                float* __restrict__ out_prob) {
    int b    = blockIdx.x;
    int lane = threadIdx.x; // 0..31 (ARGMAX_N_CHUNKS == 32)
    ArgmaxPartial p = partial[b * ARGMAX_N_CHUNKS + lane];
    float bv = p.max_val;
    int   bi = p.max_idx;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        int   oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_idx[b] = bi;
    if constexpr (WANT_PROB) {
        float se = (p.max_val > -1e29f) ? (p.sum_exp * __expf(p.max_val - bv)) : 0.0f;
        float tot = warp_sum(se);
        if (lane == 0) out_prob[b] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

void hip_argmax(hipStream_t stream, const float* logits, int32_t* out_idx, int vocab_size, int B,
                float* out_max_prob) {
    ArgmaxPartial* partial = ensure_argmax_partial_buf((size_t)B * ARGMAX_N_CHUNKS);
    dim3 g1(ARGMAX_N_CHUNKS, B);
    if (out_max_prob != nullptr) {
        k_argmax_stage1<true><<<g1, 256, 0, stream>>>(logits, partial, vocab_size);
        k_argmax_stage2<true><<<B, 32, 0, stream>>>(partial, out_idx, out_max_prob);
    } else {
        k_argmax_stage1<false><<<g1, 256, 0, stream>>>(logits, partial, vocab_size);
        k_argmax_stage2<false><<<B, 32, 0, stream>>>(partial, out_idx, nullptr);
    }
}

// ============================================================================
// GPU-side Penalties & Exact Top-64 Extraction
// ============================================================================

__global__ void k_apply_penalties(
    float* __restrict__ logits,
    int vocab_size,
    const PenaltyEntry* __restrict__ entries,
    int n_entries,
    float repeat_penalty,
    float frequency_penalty,
    float presence_penalty) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_entries) return;
    PenaltyEntry e = entries[i];
    if (e.tok < 0 || e.tok >= vocab_size) return;
    float& v = logits[(size_t)e.row * vocab_size + e.tok];
    if (repeat_penalty != 1.0f) {
        v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
    }
    v -= (float)e.count * frequency_penalty + presence_penalty;
}

void hip_apply_penalties(hipStream_t stream, float* logits, int vocab_size,
                         const PenaltyEntry* d_entries, int n_entries,
                         float repeat_penalty, float frequency_penalty, float presence_penalty) {
    if (n_entries <= 0 || d_entries == nullptr) return;
    int grid = (n_entries + 255) / 256;
    k_apply_penalties<<<grid, 256, 0, stream>>>(
        logits, vocab_size, d_entries, n_entries, repeat_penalty, frequency_penalty, presence_penalty);
}

static constexpr int TOPK_N_CHUNKS = 32;
static TopKItem* g_topk_partial_buf = nullptr;
static size_t    g_topk_partial_cap = 0;

static inline TopKItem* ensure_topk_partial_buf(size_t n_items) {
    if (n_items > g_topk_partial_cap) {
        if (g_topk_partial_buf) (void)hipFree(g_topk_partial_buf);
        g_topk_partial_cap = std::max<size_t>(n_items, (size_t)8 * TOPK_N_CHUNKS * TOPK_K);
        HIP_CHECK(hipMalloc(&g_topk_partial_buf, g_topk_partial_cap * sizeof(TopKItem)));
    }
    return g_topk_partial_buf;
}

__device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void d_bitonic_sort_512_desc(float* s_val, int32_t* s_idx) {
    int tid = threadIdx.x; // 0..255
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i | j;
            bool desc = ((i & k) == 0);
            float   vi = s_val[i],   vj = s_val[ixj];
            int32_t ii = s_idx[i],   ij = s_idx[ixj];
            bool swap_it = desc ? topk_better(vj, ij, vi, ii) : topk_better(vi, ii, vj, ij);
            if (swap_it) {
                s_val[i]   = vj; s_idx[i]   = ij;
                s_val[ixj] = vi; s_idx[ixj] = ii;
            }
            __syncthreads();
        }
    }
}

__global__ void k_topk64_stage1(const float* __restrict__ logits, TopKItem* __restrict__ partial, int vocab_size) {
    int c = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;

    int chunk = (vocab_size + TOPK_N_CHUNKS - 1) / TOPK_N_CHUNKS;
    int start = c * chunk;
    int end   = start + chunk;
    if (end > vocab_size) end = vocab_size;

    const float* row = logits + (size_t)b * vocab_size;

    __shared__ float    s_val[512];
    __shared__ int32_t  s_idx[512];
    __shared__ uint32_t s_cnt;
    __shared__ float    s_min_v;
    __shared__ int32_t  s_min_i;

    const float   NEG_INF = -3.4028234e38f;
    const int32_t MAX_ID  = 0x7fffffff;

    if (tid < 64) {
        s_val[tid] = NEG_INF;
        s_idx[tid] = MAX_ID;
    }
    if (tid == 0) {
        s_cnt   = 0;
        s_min_v = NEG_INF;
        s_min_i = MAX_ID;
    }
    __syncthreads();

    for (int base = start; base < end; base += 256) {
        int idx = base + tid;
        if (idx < end) {
            float v = row[idx];
            if (v != v) v = NEG_INF;
            if (topk_better(v, idx, s_min_v, s_min_i)) {
                uint32_t pos = atomicAdd(&s_cnt, 1u);
                s_val[64 + pos] = v;
                s_idx[64 + pos] = idx;
            }
        }
        __syncthreads();
        uint32_t cnt = s_cnt;
        if (cnt >= 192u) {
            if (tid >= (int)(64u + cnt))       { s_val[tid]       = NEG_INF; s_idx[tid]       = MAX_ID; }
            if (tid + 256 >= (int)(64u + cnt)) { s_val[tid + 256] = NEG_INF; s_idx[tid + 256] = MAX_ID; }
            __syncthreads();
            d_bitonic_sort_512_desc(s_val, s_idx);
            if (tid == 0) {
                s_min_v = s_val[63];
                s_min_i = s_idx[63];
                s_cnt   = 0;
            }
            __syncthreads();
        }
    }

    uint32_t cnt = s_cnt;
    if (cnt > 0u) {
        if (tid >= (int)(64u + cnt))       { s_val[tid]       = NEG_INF; s_idx[tid]       = MAX_ID; }
        if (tid + 256 >= (int)(64u + cnt)) { s_val[tid + 256] = NEG_INF; s_idx[tid + 256] = MAX_ID; }
        __syncthreads();
        d_bitonic_sort_512_desc(s_val, s_idx);
    }

    if (tid < 64) {
        TopKItem item;
        item.id  = s_idx[tid];
        item.val = s_val[tid];
        partial[((size_t)b * TOPK_N_CHUNKS + c) * 64 + tid] = item;
    }
}

__global__ void k_topk64_stage2(const TopKItem* __restrict__ partial, TopKItem* __restrict__ out_topk,
                                int32_t* __restrict__ out_argmax) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const TopKItem* in_row = partial + (size_t)b * TOPK_N_CHUNKS * 64;
    const int N = TOPK_N_CHUNKS * 64;

    __shared__ float    s_val[512];
    __shared__ int32_t  s_idx[512];
    __shared__ uint32_t s_cnt;
    __shared__ float    s_min_v;
    __shared__ int32_t  s_min_i;

    const float   NEG_INF = -3.4028234e38f;
    const int32_t MAX_ID  = 0x7fffffff;

    if (tid < 64) {
        s_val[tid] = NEG_INF;
        s_idx[tid] = MAX_ID;
    }
    if (tid == 0) {
        s_cnt   = 0;
        s_min_v = NEG_INF;
        s_min_i = MAX_ID;
    }
    __syncthreads();

    for (int base = 0; base < N; base += 256) {
        int idx = base + tid;
        TopKItem it = in_row[idx];
        if (it.id != MAX_ID && topk_better(it.val, it.id, s_min_v, s_min_i)) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            s_val[64 + pos] = it.val;
            s_idx[64 + pos] = it.id;
        }
        __syncthreads();
        uint32_t cnt = s_cnt;
        if (cnt >= 192u) {
            if (tid >= (int)(64u + cnt))       { s_val[tid]       = NEG_INF; s_idx[tid]       = MAX_ID; }
            if (tid + 256 >= (int)(64u + cnt)) { s_val[tid + 256] = NEG_INF; s_idx[tid + 256] = MAX_ID; }
            __syncthreads();
            d_bitonic_sort_512_desc(s_val, s_idx);
            if (tid == 0) {
                s_min_v = s_val[63];
                s_min_i = s_idx[63];
                s_cnt   = 0;
            }
            __syncthreads();
        }
    }

    uint32_t cnt = s_cnt;
    if (cnt > 0u) {
        if (tid >= (int)(64u + cnt))       { s_val[tid]       = NEG_INF; s_idx[tid]       = MAX_ID; }
        if (tid + 256 >= (int)(64u + cnt)) { s_val[tid + 256] = NEG_INF; s_idx[tid + 256] = MAX_ID; }
        __syncthreads();
        d_bitonic_sort_512_desc(s_val, s_idx);
    }

    if (tid < 64) {
        TopKItem item;
        item.id  = s_idx[tid];
        item.val = s_val[tid];
        out_topk[(size_t)b * 64 + tid] = item;
    }
    if (tid == 0 && out_argmax != nullptr) {
        out_argmax[b] = s_idx[0];
    }
}

void hip_topk64(hipStream_t stream, const float* logits, TopKItem* out_topk, int32_t* out_argmax,
                int vocab_size, int B) {
    TopKItem* partial = ensure_topk_partial_buf((size_t)B * TOPK_N_CHUNKS * TOPK_K);
    dim3 g1(TOPK_N_CHUNKS, B);
    k_topk64_stage1<<<g1, 256, 0, stream>>>(logits, partial, vocab_size);
    k_topk64_stage2<<<B, 256, 0, stream>>>(partial, out_topk, out_argmax);
}

__global__ void k_rollback_snapshots(const RollbackEntry* __restrict__ entries, int n_entries, int snap_idx) {
    int ei = blockIdx.y;
    if (ei >= n_entries) return;
    const RollbackEntry e = entries[ei];
    const uint32_t n_vec = e.n_floats >> 2;
    float4*       dst = reinterpret_cast<float4*>(e.dst);
    const float4* src = reinterpret_cast<const float4*>(e.snap_base + (size_t)snap_idx * e.n_floats);
    const uint32_t stride = (uint32_t)(gridDim.x * blockDim.x);
    for (uint32_t i = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x); i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

void hip_rollback_snapshots(hipStream_t stream, const RollbackEntry* d_entries, int n_entries, int snap_idx) {
    if (n_entries <= 0 || !d_entries) return;
    dim3 grid(16, n_entries);
    k_rollback_snapshots<<<grid, 256, 0, stream>>>(d_entries, n_entries, snap_idx);
}

void hip_prealloc_scratch() {
    (void)ensure_q8_1_buf(4096);
    (void)ensure_moe_hq_buf(8192);
    (void)ensure_argmax_partial_buf((size_t)8 * ARGMAX_N_CHUNKS);
    (void)ensure_topk_partial_buf((size_t)8 * TOPK_N_CHUNKS * TOPK_K);
    (void)ensure_hc_bar_buf();
    (void)can_use_hc_1launch(1);
    if (g_gdn_cap < 512) {
        if (g_gdn_tmp) (void)hipFree(g_gdn_tmp);
        g_gdn_cap = 512;
        HIP_CHECK(hipMalloc(&g_gdn_tmp, (size_t)g_gdn_cap * 4096 * sizeof(float)));
    }
    if (g_ple_buf_cap < 512) {
        if (g_ple_gated_buf) (void)hipFree(g_ple_gated_buf);
        if (g_ple_norm_buf)  (void)hipFree(g_ple_norm_buf);
        g_ple_buf_cap = 512;
        HIP_CHECK(hipMalloc(&g_ple_gated_buf, (size_t)g_ple_buf_cap * 8192 * sizeof(float)));
        HIP_CHECK(hipMalloc(&g_ple_norm_buf,  (size_t)g_ple_buf_cap * 8192 * sizeof(float)));
    }
}

} // namespace rq
