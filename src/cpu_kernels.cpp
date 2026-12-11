#include "cpu_kernels.hpp"
#include "iq_tables.hpp"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <unordered_map>

namespace rq {

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

void dequant_row_bf16(const uint16_t* x, float* y, int k) {
    for (int i = 0; i < k; ++i) y[i] = bf16_to_fp32(x[i]);
}

void dequant_row_f16(const uint16_t* x, float* y, int k) {
    for (int i = 0; i < k; ++i) y[i] = fp16_to_fp32(x[i]);
}

void dequant_row_iq4_nl(const block_iq4_nl* x, float* y, int k) {
    const int nb = k / QK4_NL;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs = x[i].qs;
        for (int j = 0; j < 16; ++j) {
            y[j +  0] = d * KVALUES_IQ4NL[qs[j] & 0xF];
            y[j + 16] = d * KVALUES_IQ4NL[qs[j] >>  4];
        }
        y += 32;
    }
}

void dequant_row_q8_0(const block_q8_0* x, float* y, int k) {
    const int nb = k / QK8_0;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < 32; ++j) {
            y[j] = d * x[i].qs[j];
        }
        y += 32;
    }
}

void dequant_row_q4_k(const block_q4_K* x, float* y, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* q = x[i].qs;
        const float d   = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >>  4) - m2;
            q += 32; is += 2;
        }
    }
}

void dequant_row_q5_k(const block_q5_K* x, float* y, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* ql = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const float d   = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >>  4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
}

void dequant_row_q6_k(const block_q6_K* x, float* y, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t*  sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

void quantize_row_q8_k(const float* x, block_q8_K* y, int k) {
    const int nb = k / QK_K;
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vmin = _mm512_set1_ps(-127.0f);
    const __m512 vmax = _mm512_set1_ps( 127.0f);

    for (int i = 0; i < nb; ++i) {
        const float* xi = x + i * QK_K;
        __m512 m0 = _mm512_setzero_ps();
        __m512 m1 = _mm512_setzero_ps();
        for (int j = 0; j < QK_K; j += 32) {
            m0 = _mm512_max_ps(m0, _mm512_and_ps(_mm512_loadu_ps(xi + j), abs_mask));
            m1 = _mm512_max_ps(m1, _mm512_and_ps(_mm512_loadu_ps(xi + j + 16), abs_mask));
        }
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float id = 127.0f / amax;
        y[i].d = amax / 127.0f;
        const __m512 vid = _mm512_set1_ps(id);
        for (int g = 0; g < 16; ++g) {
            __m512 v = _mm512_mul_ps(_mm512_loadu_ps(xi + g * 16), vid);
            v = _mm512_max_ps(vmin, _mm512_min_ps(vmax, v));
            __m512i qi = _mm512_cvtps_epi32(v);
            y[i].bsums[g] = (int16_t)_mm512_reduce_add_epi32(qi);
            __m128i qb = _mm512_cvtepi32_epi8(qi);
            _mm_storeu_si128((__m128i*)(y[i].qs + g * 16), qb);
        }
    }
}

// AVX-512 VNNI dot product for Q4_K x Q8_K
float vec_dot_q4_k_q8_k(int k, const block_q4_K* __restrict__ x, const block_q8_K* __restrict__ y) {
    const int nb = k / QK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d    = fp16_to_fp32(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;

        uint8_t sc[8], m[8];
        for (int j = 0; j < 8; ++j) {
            get_scale_min_k4(j, x[i].scales, &sc[j], &m[j]);
        }

        // Min contribution using bsums
        int32_t sum_m = 0;
        for (int j = 0; j < 8; ++j) {
            sum_m += (int32_t)m[j] * ((int32_t)y[i].bsums[2 * j] + (int32_t)y[i].bsums[2 * j + 1]);
        }

        __m512i acc_i32 = _mm512_setzero_si512();
        const uint8_t* qs = x[i].qs;
        const int8_t*  yq = y[i].qs;

        for (int g = 0; g < 4; ++g) {
            __m256i q256 = _mm256_loadu_si256((const __m256i*)(qs + g * 32));
            __m256i qlo  = _mm256_and_si256(q256, low_mask);
            __m256i qhi  = _mm256_and_si256(_mm256_srli_epi16(q256, 4), low_mask);
            __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
            __m512i y512 = _mm512_loadu_si512((const void*)(yq + g * 64));

            __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, y512);
            // Lanes 0..7 get sc[2*g], lanes 8..15 get sc[2*g+1]
            __m256i sc_lo = _mm256_set1_epi32((int32_t)sc[2 * g + 0]);
            __m256i sc_hi = _mm256_set1_epi32((int32_t)sc[2 * g + 1]);
            __m512i vsc   = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
            acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(prod, vsc));
        }

        int32_t sum_q = _mm512_reduce_add_epi32(acc_i32);
        sumf += d * (float)sum_q - dmin * (float)sum_m;
    }
    return sumf;
}

// AVX-512 VNNI dot product for Q5_K x Q8_K
float vec_dot_q5_k_q8_k(int k, const block_q5_K* __restrict__ x, const block_q8_K* __restrict__ y) {
    const int nb = k / QK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i bit16    = _mm256_set1_epi8(16);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d    = fp16_to_fp32(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;

        uint8_t sc[8], m[8];
        for (int j = 0; j < 8; ++j) {
            get_scale_min_k4(j, x[i].scales, &sc[j], &m[j]);
        }

        int32_t sum_m = 0;
        for (int j = 0; j < 8; ++j) {
            sum_m += (int32_t)m[j] * ((int32_t)y[i].bsums[2 * j] + (int32_t)y[i].bsums[2 * j + 1]);
        }

        __m512i acc_i32 = _mm512_setzero_si512();
        const uint8_t* qs = x[i].qs;
        const __m256i  qh = _mm256_loadu_si256((const __m256i*)x[i].qh);
        const int8_t*  yq = y[i].qs;

        uint8_t u1 = 1, u2 = 2;
        for (int g = 0; g < 4; ++g) {
            __m256i q256 = _mm256_loadu_si256((const __m256i*)(qs + g * 32));
            __m256i qlo  = _mm256_and_si256(q256, low_mask);
            __m256i qhi  = _mm256_and_si256(_mm256_srli_epi16(q256, 4), low_mask);

            __mmask32 m1 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)u1));
            __mmask32 m2 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)u2));
            qlo = _mm256_mask_add_epi8(qlo, m1, qlo, bit16);
            qhi = _mm256_mask_add_epi8(qhi, m2, qhi, bit16);

            __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
            __m512i y512 = _mm512_loadu_si512((const void*)(yq + g * 64));

            __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, y512);
            __m256i sc_lo = _mm256_set1_epi32((int32_t)sc[2 * g + 0]);
            __m256i sc_hi = _mm256_set1_epi32((int32_t)sc[2 * g + 1]);
            __m512i vsc   = _mm512_inserti64x4(_mm512_castsi256_si512(sc_lo), sc_hi, 1);
            acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(prod, vsc));

            u1 <<= 2;
            u2 <<= 2;
        }

        int32_t sum_q = _mm512_reduce_add_epi32(acc_i32);
        sumf += d * (float)sum_q - dmin * (float)sum_m;
    }
    return sumf;
}

// AVX-512 VNNI dot product for Q6_K x Q8_K
float vec_dot_q6_k_q8_k(int k, const block_q6_K* __restrict__ x, const block_q8_K* __restrict__ y) {
    const int nb = k / QK_K;
    const __m256i low4  = _mm256_set1_epi8(0x0F);
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t*  sc = x[i].scales;
        const int8_t*  yq = y[i].qs;

        // Subtract 32 * sum_{is=0..15} sc[is] * bsums[is]
        int32_t sum_offset = 0;
        for (int is = 0; is < 16; ++is) {
            sum_offset += (int32_t)sc[is] * (int32_t)y[i].bsums[is];
        }

        __m512i acc_i32 = _mm512_setzero_si512();
        for (int n = 0; n < 2; ++n) {
            const uint8_t* qln = ql + n * 64;
            const uint8_t* qhn = qh + n * 32;
            const int8_t*  scn = sc + n * 8;
            const int8_t*  yqn = yq + n * 128;

            __m256i ql0 = _mm256_loadu_si256((const __m256i*)(qln +  0));
            __m256i ql1 = _mm256_loadu_si256((const __m256i*)(qln + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i*)(qhn));

            __m256i q1 = _mm256_or_si256(
                _mm256_and_si256(ql0, low4),
                _mm256_slli_epi16(_mm256_and_si256(qhv, mask2), 4));
            __m256i q2 = _mm256_or_si256(
                _mm256_and_si256(ql1, low4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask2), 4));
            __m256i q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), low4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask2), 4));
            __m256i q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), low4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask2), 4));

            // First 64 elements: q1 (0..31) + q2 (32..63)
            // Scales per 16 elements (4 i32 lanes each): scn[0], scn[1], scn[2], scn[3]
            __m512i q12 = _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1);
            __m512i y12 = _mm512_loadu_si512((const void*)(yqn + 0));
            __m512i p12 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q12, y12);
            __m512i s12 = _mm512_set_epi32(
                scn[3], scn[3], scn[3], scn[3],
                scn[2], scn[2], scn[2], scn[2],
                scn[1], scn[1], scn[1], scn[1],
                scn[0], scn[0], scn[0], scn[0]);
            acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(p12, s12));

            // Second 64 elements: q3 (64..95) + q4 (96..127)
            // Scales: scn[4], scn[5], scn[6], scn[7]
            __m512i q34 = _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1);
            __m512i y34 = _mm512_loadu_si512((const void*)(yqn + 64));
            __m512i p34 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q34, y34);
            __m512i s34 = _mm512_set_epi32(
                scn[7], scn[7], scn[7], scn[7],
                scn[6], scn[6], scn[6], scn[6],
                scn[5], scn[5], scn[5], scn[5],
                scn[4], scn[4], scn[4], scn[4]);
            acc_i32 = _mm512_add_epi32(acc_i32, _mm512_mullo_epi32(p34, s34));
        }

        int32_t sum_q = _mm512_reduce_add_epi32(acc_i32);
        sumf += d * (float)(sum_q - 32 * sum_offset);
    }
    return sumf;
}

// ============================================================================
// AVX-512 VNNI IQ quantization dot products (single-token & unpack-once multi-token)
// Uses _mm512_dpbusd_epi32(acc, grid_u8, sign_flipped_y_i8); safe because y.qs in [-127, 127].
// ============================================================================

static inline __m512i load_y_with_signs(const int8_t* y_qs, uint64_t neg_mask) {
    __m512i yv = _mm512_loadu_si512((const void*)y_qs);
    return _mm512_mask_sub_epi8(yv, (__mmask64)neg_mask, _mm512_setzero_si512(), yv);
}

static inline void unpack_block_iq2_xxs(const block_iq2_xxs& blk, __m512i q512[4], uint64_t negm[4], __m512i vsc[4]) {
    for (int g = 0; g < 4; ++g) {
        uint64_t w[8];
        uint64_t nm = 0;
        int32_t s[2];
        for (int h = 0; h < 2; ++h) {
            int ib32 = g * 2 + h;
            uint32_t aux32[2];
            std::memcpy(aux32, blk.qs + 4 * ib32, 8);
            const uint8_t* aux8 = (const uint8_t*)aux32;
            s[h] = (int32_t)(2 * (aux32[1] >> 28) + 1);
            for (int l = 0; l < 4; ++l) {
                w[h * 4 + l] = iq2xxs_grid[aux8[l]];
                uint8_t s8 = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                nm |= (uint64_t)s8 << ((h * 4 + l) * 8);
            }
        }
        q512[g] = _mm512_loadu_si512((const void*)w);
        negm[g] = nm;
        vsc[g]  = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s[0])),
                                     _mm256_set1_epi32(s[1]), 1);
    }
}

static inline void unpack_block_iq2_xs(const block_iq2_xs& blk, __m512i q512[4], uint64_t negm[4], __m512i vsc[4]) {
    for (int g = 0; g < 4; ++g) {
        uint64_t w[8];
        uint64_t nm = 0;
        int32_t s[4];
        for (int h = 0; h < 2; ++h) {
            int ib32 = g * 2 + h;
            s[h * 2 + 0] = 2 * (blk.scales[ib32] & 0x0F) + 1;
            s[h * 2 + 1] = 2 * (blk.scales[ib32] >> 4) + 1;
            for (int l = 0; l < 4; ++l) {
                uint16_t q = blk.qs[4 * ib32 + l];
                w[h * 4 + l] = iq2xs_grid[q & 511];
                uint8_t s8 = ksigns_iq2xs[q >> 9];
                nm |= (uint64_t)s8 << ((h * 4 + l) * 8);
            }
        }
        q512[g] = _mm512_loadu_si512((const void*)w);
        negm[g] = nm;
        vsc[g]  = _mm512_set_epi32(s[3],s[3],s[3],s[3], s[2],s[2],s[2],s[2],
                                   s[1],s[1],s[1],s[1], s[0],s[0],s[0],s[0]);
    }
}

static inline void unpack_block_iq2_s(const block_iq2_s& blk, __m512i q512[4], uint64_t negm[4], __m512i vsc[4]) {
    const uint8_t* qs = blk.qs;
    const uint8_t* signs = blk.qs + QK_K / 8;
    for (int g = 0; g < 4; ++g) {
        uint64_t w[8];
        uint64_t nm = 0;
        int32_t s[4];
        for (int h = 0; h < 2; ++h) {
            int ib32 = g * 2 + h;
            s[h * 2 + 0] = 2 * (blk.scales[ib32] & 0x0F) + 1;
            s[h * 2 + 1] = 2 * (blk.scales[ib32] >> 4) + 1;
            uint32_t qh = blk.qh[ib32];
            for (int l = 0; l < 4; ++l) {
                uint32_t idx = qs[4 * ib32 + l] | ((qh << (8 - 2 * l)) & 0x300u);
                w[h * 4 + l] = iq2s_grid[idx];
                nm |= (uint64_t)signs[4 * ib32 + l] << ((h * 4 + l) * 8);
            }
        }
        q512[g] = _mm512_loadu_si512((const void*)w);
        negm[g] = nm;
        vsc[g]  = _mm512_set_epi32(s[3],s[3],s[3],s[3], s[2],s[2],s[2],s[2],
                                   s[1],s[1],s[1],s[1], s[0],s[0],s[0],s[0]);
    }
}

static inline void unpack_block_iq3_xxs(const block_iq3_xxs& blk, __m512i q512[4], uint64_t negm[4], __m512i vsc[4]) {
    const uint8_t* qs = blk.qs;
    const uint8_t* sc_s = blk.qs + QK_K / 4;
    for (int g = 0; g < 4; ++g) {
        uint32_t w[16];
        uint64_t nm = 0;
        int32_t s[2];
        for (int h = 0; h < 2; ++h) {
            int ib32 = g * 2 + h;
            uint32_t aux32;
            std::memcpy(&aux32, sc_s + 4 * ib32, 4);
            s[h] = (int32_t)(2 * (aux32 >> 28) + 1);
            for (int l = 0; l < 4; ++l) {
                w[h * 8 + 2 * l + 0] = iq3xxs_grid[qs[8 * ib32 + 2 * l + 0]];
                w[h * 8 + 2 * l + 1] = iq3xxs_grid[qs[8 * ib32 + 2 * l + 1]];
                uint8_t s8 = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                nm |= (uint64_t)s8 << ((h * 4 + l) * 8);
            }
        }
        q512[g] = _mm512_loadu_si512((const void*)w);
        negm[g] = nm;
        vsc[g]  = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s[0])),
                                     _mm256_set1_epi32(s[1]), 1);
    }
}

static inline void unpack_block_iq3_s(const block_iq3_s& blk, __m512i q512[4], uint64_t negm[4], __m512i vsc[4]) {
    for (int g = 0; g < 4; ++g) {
        uint32_t w[16];
        uint64_t nm = 0;
        int32_t s0 = 1 + 2 * (blk.scales[g] & 0x0F);
        int32_t s1 = 1 + 2 * (blk.scales[g] >> 4);
        for (int h = 0; h < 2; ++h) {
            int ib32 = g * 2 + h;
            uint32_t qh = blk.qh[ib32];
            for (int l = 0; l < 4; ++l) {
                uint32_t i0 = blk.qs[8 * ib32 + 2 * l + 0] | ((qh << (8 - 2 * l)) & 256u);
                uint32_t i1 = blk.qs[8 * ib32 + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);
                w[h * 8 + 2 * l + 0] = iq3s_grid[i0];
                w[h * 8 + 2 * l + 1] = iq3s_grid[i1];
                nm |= (uint64_t)blk.signs[4 * ib32 + l] << ((h * 4 + l) * 8);
            }
        }
        q512[g] = _mm512_loadu_si512((const void*)w);
        negm[g] = nm;
        vsc[g]  = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(s0)),
                                     _mm256_set1_epi32(s1), 1);
    }
}

template <typename BlockT, void (*UnpackFn)(const BlockT&, __m512i[4], uint64_t[4], __m512i[4]), int SCALE_DENOM>
static inline void vec_dot_multi_iq_generic(int k, const BlockT* __restrict__ x,
                                            const block_q8_K* const* __restrict__ ys, int M, float* out) {
    const int nb = k / QK_K;
    const float inv_denom = 1.0f / (float)SCALE_DENOM;
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_fp32(x[i].d) * inv_denom;
        __m512i q512[4], vsc[4];
        uint64_t negm[4];
        UnpackFn(x[i], q512, negm, vsc);
        for (int m = 0; m < M; ++m) {
            const block_q8_K& y = ys[m][i];
            __m512i acc = _mm512_setzero_si512();
            for (int g = 0; g < 4; ++g) {
                __m512i yv = load_y_with_signs(y.qs + g * 64, negm[g]);
                __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512[g], yv);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, vsc[g]));
            }
            out[m] += (dx * y.d) * (float)_mm512_reduce_add_epi32(acc);
        }
    }
}

float vec_dot_iq2_xxs_q8_k(int k, const block_iq2_xxs* x, const block_q8_K* y) {
    float r = 0.0f;
    vec_dot_multi_iq_generic<block_iq2_xxs, unpack_block_iq2_xxs, 8>(k, x, &y, 1, &r);
    return r;
}

float vec_dot_iq2_xs_q8_k(int k, const block_iq2_xs* x, const block_q8_K* y) {
    float r = 0.0f;
    vec_dot_multi_iq_generic<block_iq2_xs, unpack_block_iq2_xs, 8>(k, x, &y, 1, &r);
    return r;
}

float vec_dot_iq2_s_q8_k(int k, const block_iq2_s* x, const block_q8_K* y) {
    float r = 0.0f;
    vec_dot_multi_iq_generic<block_iq2_s, unpack_block_iq2_s, 8>(k, x, &y, 1, &r);
    return r;
}

float vec_dot_iq3_xxs_q8_k(int k, const block_iq3_xxs* x, const block_q8_K* y) {
    float r = 0.0f;
    vec_dot_multi_iq_generic<block_iq3_xxs, unpack_block_iq3_xxs, 4>(k, x, &y, 1, &r);
    return r;
}

float vec_dot_iq3_s_q8_k(int k, const block_iq3_s* x, const block_q8_K* y) {
    float r = 0.0f;
    vec_dot_multi_iq_generic<block_iq3_s, unpack_block_iq3_s, 1>(k, x, &y, 1, &r);
    return r;
}

static inline void vec_dot_multi_iq1_s(int k, const block_iq1_s* __restrict__ x,
                                       const block_q8_K* const* __restrict__ ys, int M, float* out) {
    const int nb = k / QK_K;
    const __m512i vones = _mm512_set1_epi8(1);
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_fp32(x[i].d);
        __m512i q512[4], vsc[4];
        float dlt[8];
        int32_t sc8[8];
        for (int g = 0; g < 4; ++g) {
            uint64_t w[8];
            for (int h = 0; h < 2; ++h) {
                int ib = g * 2 + h;
                uint16_t qh = x[i].qh[ib];
                sc8[ib] = 2 * ((qh >> 12) & 7) + 1;
                dlt[ib] = ((qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA) - 1.0f;
                for (int l = 0; l < 4; ++l) {
                    w[h * 4 + l] = iq1s_grid[x[i].qs[4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
                }
            }
            q512[g] = _mm512_add_epi8(_mm512_loadu_si512((const void*)w), vones);
            vsc[g]  = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc8[g * 2 + 0])),
                                         _mm256_set1_epi32(sc8[g * 2 + 1]), 1);
        }
        for (int m = 0; m < M; ++m) {
            const block_q8_K& y = ys[m][i];
            __m512i acc = _mm512_setzero_si512();
            for (int g = 0; g < 4; ++g) {
                __m512i yv = _mm512_loadu_si512((const void*)(y.qs + g * 64));
                __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512[g], yv);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, vsc[g]));
            }
            float corr = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                corr += (float)sc8[ib] * dlt[ib] * (float)((int32_t)y.bsums[2 * ib] + (int32_t)y.bsums[2 * ib + 1]);
            }
            out[m] += (dx * y.d) * ((float)_mm512_reduce_add_epi32(acc) + corr);
        }
    }
}

float vec_dot_iq1_s_q8_k(int k, const block_iq1_s* x, const block_q8_K* y) {
    float r = 0.0f;
    vec_dot_multi_iq1_s(k, x, &y, 1, &r);
    return r;
}

static inline void vec_dot_multi_iq1_m(int k, const block_iq1_m* __restrict__ x,
                                       const block_q8_K* const* __restrict__ ys, int M, float* out) {
    const int nb = k / QK_K;
    const __m512i vones = _mm512_set1_epi8(1);
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int i = 0; i < nb; ++i) {
        uint16_t sc[4];
        std::memcpy(sc, x[i].scales, 8);
        uint16_t scale_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                             ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
        const float dx = fp16_to_fp32(scale_u16);

        __m512i q512[4], vsc[4];
        float dlt32[32];
        int32_t sc16[16];
        for (int g = 0; g < 4; ++g) {
            uint64_t w[8];
            for (int h = 0; h < 2; ++h) {
                int ib = g * 2 + h;
                int tmp = sc[ib / 2] >> (6 * (ib % 2));
                int32_t dl1 = 2 * ((tmp >> 0) & 7) + 1;
                int32_t dl2 = 2 * ((tmp >> 3) & 7) + 1;
                sc16[ib * 2 + 0] = dl1;
                sc16[ib * 2 + 1] = dl2;
                uint8_t qh0 = x[i].qh[2 * ib + 0];
                uint8_t qh1 = x[i].qh[2 * ib + 1];
                const uint8_t* qs = x[i].qs + 4 * ib;
                uint16_t idx[4] = {
                    (uint16_t)(qs[0] | (((uint16_t)qh0 << 8) & 0x700u)),
                    (uint16_t)(qs[1] | (((uint16_t)qh0 << 4) & 0x700u)),
                    (uint16_t)(qs[2] | (((uint16_t)qh1 << 8) & 0x700u)),
                    (uint16_t)(qs[3] | (((uint16_t)qh1 << 4) & 0x700u)),
                };
                dlt32[ib * 4 + 0] = ((qh0 & 0x08u) ? -IQ1M_DELTA : IQ1M_DELTA) - 1.0f;
                dlt32[ib * 4 + 1] = ((qh0 & 0x80u) ? -IQ1M_DELTA : IQ1M_DELTA) - 1.0f;
                dlt32[ib * 4 + 2] = ((qh1 & 0x08u) ? -IQ1M_DELTA : IQ1M_DELTA) - 1.0f;
                dlt32[ib * 4 + 3] = ((qh1 & 0x80u) ? -IQ1M_DELTA : IQ1M_DELTA) - 1.0f;
                for (int l = 0; l < 4; ++l) w[h * 4 + l] = iq1s_grid[idx[l]];
            }
            q512[g] = _mm512_add_epi8(_mm512_loadu_si512((const void*)w), vones);
            int b0 = g * 4;
            vsc[g]  = _mm512_set_epi32(sc16[b0+3],sc16[b0+3],sc16[b0+3],sc16[b0+3],
                                       sc16[b0+2],sc16[b0+2],sc16[b0+2],sc16[b0+2],
                                       sc16[b0+1],sc16[b0+1],sc16[b0+1],sc16[b0+1],
                                       sc16[b0+0],sc16[b0+0],sc16[b0+0],sc16[b0+0]);
        }
        for (int m = 0; m < M; ++m) {
            const block_q8_K& y = ys[m][i];
            __m512i acc = _mm512_setzero_si512();
            for (int g = 0; g < 4; ++g) {
                __m512i yv = _mm512_loadu_si512((const void*)(y.qs + g * 64));
                __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512[g], yv);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, vsc[g]));
            }
            float corr = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                const int8_t* yq = y.qs + ib * 32;
                int32_t sy0 = 0, sy1 = 0, sy2 = 0, sy3 = 0;
                for (int j = 0; j < 8; ++j) {
                    sy0 += yq[j +  0];
                    sy1 += yq[j +  8];
                    sy2 += yq[j + 16];
                    sy3 += yq[j + 24];
                }
                corr += (float)sc16[ib * 2 + 0] * (dlt32[ib * 4 + 0] * sy0 + dlt32[ib * 4 + 1] * sy1)
                      + (float)sc16[ib * 2 + 1] * (dlt32[ib * 4 + 2] * sy2 + dlt32[ib * 4 + 3] * sy3);
            }
            out[m] += (dx * y.d) * ((float)_mm512_reduce_add_epi32(acc) + corr);
        }
    }
}

float vec_dot_iq1_m_q8_k(int k, const block_iq1_m* x, const block_q8_K* y) {
    float r = 0.0f;
    vec_dot_multi_iq1_m(k, x, &y, 1, &r);
    return r;
}

static inline void vec_dot_multi_iq4_xs(int k, const block_iq4_xs* __restrict__ x,
                                        const block_q8_K* const* __restrict__ ys, int M, float* out) {
    const int nb = k / QK_K;
    // Offset KVALUES_IQ4NL by +128 so every entry is unsigned [1, 241] for dpbusd
    alignas(16) static constexpr uint8_t KVAL_U8[16] = {
        1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241
    };
    const __m128i lut = _mm_loadu_si128((const __m128i*)KVAL_U8);
    const __m128i low4 = _mm_set1_epi8(0x0F);
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_fp32(x[i].d);
        __m512i q512[4], vsc[4];
        int32_t dl8[8];
        for (int g = 0; g < 4; ++g) {
            __m128i b[4];
            for (int h = 0; h < 2; ++h) {
                int ib = g * 2 + h;
                int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                         (((x[i].scales_h >> (2 * ib)) & 3) << 4);
                dl8[ib] = ls - 32;
                __m128i qraw = _mm_loadu_si128((const __m128i*)(x[i].qs + ib * 16));
                b[h * 2 + 0] = _mm_shuffle_epi8(lut, _mm_and_si128(qraw, low4));
                b[h * 2 + 1] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qraw, 4), low4));
            }
            __m256i lo256 = _mm256_inserti128_si256(_mm256_castsi128_si256(b[0]), b[1], 1);
            __m256i hi256 = _mm256_inserti128_si256(_mm256_castsi128_si256(b[2]), b[3], 1);
            q512[g] = _mm512_inserti64x4(_mm512_castsi256_si512(lo256), hi256, 1);
            vsc[g]  = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(dl8[g * 2 + 0])),
                                         _mm256_set1_epi32(dl8[g * 2 + 1]), 1);
        }
        for (int m = 0; m < M; ++m) {
            const block_q8_K& y = ys[m][i];
            __m512i acc = _mm512_setzero_si512();
            for (int g = 0; g < 4; ++g) {
                __m512i yv = _mm512_loadu_si512((const void*)(y.qs + g * 64));
                __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512[g], yv);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, vsc[g]));
            }
            int32_t sum_off = 0;
            for (int ib = 0; ib < 8; ++ib) {
                sum_off += dl8[ib] * ((int32_t)y.bsums[2 * ib] + (int32_t)y.bsums[2 * ib + 1]);
            }
            out[m] += (dx * y.d) * (float)(_mm512_reduce_add_epi32(acc) - 128 * sum_off);
        }
    }
}

float vec_dot_iq4_xs_q8_k(int k, const block_iq4_xs* x, const block_q8_K* y) {
    float r = 0.0f;
    vec_dot_multi_iq4_xs(k, x, &y, 1, &r);
    return r;
}

static inline float vec_dot_dispatch(GGMLType t, int k, const uint8_t* row_ptr, const block_q8_K* y) {
    switch (t) {
        case GGMLType::Q4_K:    return vec_dot_q4_k_q8_k(k, (const block_q4_K*)row_ptr, y);
        case GGMLType::Q5_K:    return vec_dot_q5_k_q8_k(k, (const block_q5_K*)row_ptr, y);
        case GGMLType::Q6_K:    return vec_dot_q6_k_q8_k(k, (const block_q6_K*)row_ptr, y);
        case GGMLType::IQ2_XXS: return vec_dot_iq2_xxs_q8_k(k, (const block_iq2_xxs*)row_ptr, y);
        case GGMLType::IQ2_XS:  return vec_dot_iq2_xs_q8_k(k, (const block_iq2_xs*)row_ptr, y);
        case GGMLType::IQ2_S:   return vec_dot_iq2_s_q8_k(k, (const block_iq2_s*)row_ptr, y);
        case GGMLType::IQ3_XXS: return vec_dot_iq3_xxs_q8_k(k, (const block_iq3_xxs*)row_ptr, y);
        case GGMLType::IQ3_S:   return vec_dot_iq3_s_q8_k(k, (const block_iq3_s*)row_ptr, y);
        case GGMLType::IQ1_S:   return vec_dot_iq1_s_q8_k(k, (const block_iq1_s*)row_ptr, y);
        case GGMLType::IQ1_M:   return vec_dot_iq1_m_q8_k(k, (const block_iq1_m*)row_ptr, y);
        case GGMLType::IQ4_XS:  return vec_dot_iq4_xs_q8_k(k, (const block_iq4_xs*)row_ptr, y);
        default: return 0.0f;
    }
}

// ============================================================================
// Persistent low-latency spin thread pool pinned to physical cores 0..n-1
// ============================================================================

static void pin_thread_to_core(int core_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
}

CpuPool::CpuPool(int n_threads) : n_threads_(n_threads) {
    x_q8k_.resize(16);
    h_buf_.resize(8 * 1024);
    h_q8k_.resize(8 * 4);

    // Pin main/calling thread? Leave main thread flexible or pin workers to cores 1..n-1
    // Actually workers get cores 1..n_threads-1, caller runs tid=0 on core 0 (if pinned by caller)
    workers_.reserve(n_threads_ - 1);
    for (int t = 1; t < n_threads_; ++t) {
        workers_.emplace_back([this, t]() {
            pin_thread_to_core(t);
            uint64_t my_epoch = 0;
            while (true) {
                uint64_t cur = epoch_.load(std::memory_order_acquire);
                int spins = 0;
                while (cur == my_epoch) {
                    if (stop_.load(std::memory_order_relaxed)) return;
                    if (active_spin_.load(std::memory_order_relaxed) || spins < 4000) {
                        __builtin_ia32_pause();
                        ++spins;
                    } else {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                    cur = epoch_.load(std::memory_order_acquire);
                }
                my_epoch = cur;
                if (stop_.load(std::memory_order_relaxed)) return;
                (*current_fn_)(t, n_threads_);
                done_count_.fetch_add(1, std::memory_order_release);
            }
        });
    }
}

CpuPool::~CpuPool() {
    stop_.store(true, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_release);
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void CpuPool::parallel_for(const std::function<void(int, int)>& fn) {
    if (n_threads_ <= 1) {
        fn(0, 1);
        return;
    }
    current_fn_ = &fn;
    done_count_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_release);

    fn(0, n_threads_);

    const int target = n_threads_ - 1;
    while (done_count_.load(std::memory_order_acquire) < target) {
        __builtin_ia32_pause();
    }
}

void CpuPool::run_moe_single(
    const float* x_in,
    float* out,
    const CpuExpertTask* tasks,
    int n_tasks,
    int n_embd,
    int n_ff) {
    if (n_tasks <= 0) {
        std::memset(out, 0, n_embd * sizeof(float));
        return;
    }

    const int nb_embd = n_embd / QK_K;
    const int nb_ff   = n_ff / QK_K;
    if ((int)x_q8k_.size() < nb_embd) x_q8k_.resize(nb_embd);
    if ((int)h_buf_.size() < n_tasks * n_ff) h_buf_.resize(n_tasks * n_ff);
    if ((int)h_q8k_.size() < n_tasks * nb_ff) h_q8k_.resize(n_tasks * nb_ff);

    // 1. Quantize x_in once
    quantize_row_q8_k(x_in, x_q8k_.data(), n_embd);

    // 2. Parallel Gate + Up + SiLU across ALL (task, row) pairs in ONE dispatch
    const int total_gu_rows = n_tasks * n_ff;
    parallel_for([&](int tid, int nth) {
        int r0 = (total_gu_rows * tid) / nth;
        int r1 = (total_gu_rows * (tid + 1)) / nth;
        for (int idx = r0; idx < r1; ++idx) {
            int ti = idx / n_ff;
            int r  = idx - ti * n_ff;
            const auto& tk = tasks[ti];
            const size_t rb = ggml_row_bytes(tk.gu_type, n_embd);
            const uint8_t* gp = (const uint8_t*)tk.gate_ptr + (size_t)r * rb;
            const uint8_t* up = (const uint8_t*)tk.up_ptr   + (size_t)r * rb;
            if (r + 2 < n_ff) {
                _mm_prefetch((const char*)(gp + 2 * rb), _MM_HINT_T0);
                _mm_prefetch((const char*)(up + 2 * rb), _MM_HINT_T0);
            }
            float g = vec_dot_dispatch(tk.gu_type, n_embd, gp, x_q8k_.data());
            float u = vec_dot_dispatch(tk.gu_type, n_embd, up, x_q8k_.data());
            h_buf_[idx] = silu_f32(g) * u;
        }
    });

    // 3. Quantize h_buf for each task (512 floats each -> ~0.2 us total!)
    for (int ti = 0; ti < n_tasks; ++ti) {
        quantize_row_q8_k(h_buf_.data() + ti * n_ff, h_q8k_.data() + ti * nb_ff, n_ff);
    }

    // 4. Parallel Down projection: each thread owns a disjoint slice of output rows [r0, r1)
    //    and accumulates ALL tasks -> ZERO write contention!
    parallel_for([&](int tid, int nth) {
        int r0 = (n_embd * tid) / nth;
        int r1 = (n_embd * (tid + 1)) / nth;
        // Initialize slice
        for (int r = r0; r < r1; ++r) out[r] = 0.0f;
        for (int ti = 0; ti < n_tasks; ++ti) {
            const auto& tk = tasks[ti];
            const size_t rb = ggml_row_bytes(tk.down_type, n_ff);
            const uint8_t* dp_base = (const uint8_t*)tk.down_ptr;
            const block_q8_K* hq = h_q8k_.data() + ti * nb_ff;
            const float w = tk.weight;
            for (int r = r0; r < r1; ++r) {
                const uint8_t* dp = dp_base + (size_t)r * rb;
                if (r + 4 < r1) {
                    _mm_prefetch((const char*)(dp + 4 * rb), _MM_HINT_T0);
                }
                out[r] += w * vec_dot_dispatch(tk.down_type, n_ff, dp, hq);
            }
        }
    });
}

// Unpack-once multi-token AVX-512 VNNI dot products (dots 1 weight row against M tokens [1..8] at once!)
template <int MAX_M>
static inline void vec_dot_multi_q4_k(int k, const block_q4_K* __restrict__ x,
                                      const block_q8_K* const* __restrict__ ys, int M, float* out) {
    const int nb = k / QK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    for (int m = 0; m < M; ++m) out[m] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float dx    = fp16_to_fp32(x[i].d);
        const float dminx = fp16_to_fp32(x[i].dmin);
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) get_scale_min_k4(j, x[i].scales, &sc[j], &mn[j]);

        // Unpack all 4 x 64-byte weight chunks ONCE!
        __m512i q512[4], vsc[4];
        const uint8_t* qs = x[i].qs;
        for (int g = 0; g < 4; ++g) {
            __m256i q256 = _mm256_loadu_si256((const __m256i*)(qs + g * 32));
            __m256i qlo  = _mm256_and_si256(q256, low_mask);
            __m256i qhi  = _mm256_and_si256(_mm256_srli_epi16(q256, 4), low_mask);
            q512[g] = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
            vsc[g]  = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)sc[2*g])),
                                         _mm256_set1_epi32((int32_t)sc[2*g+1]), 1);
        }

        for (int m = 0; m < M; ++m) {
            const block_q8_K& y = ys[m][i];
            int32_t sum_m = 0;
            for (int j = 0; j < 8; ++j)
                sum_m += (int32_t)mn[j] * ((int32_t)y.bsums[2*j] + (int32_t)y.bsums[2*j+1]);
            __m512i acc = _mm512_setzero_si512();
            for (int g = 0; g < 4; ++g) {
                __m512i y512 = _mm512_loadu_si512((const void*)(y.qs + g * 64));
                __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512[g], y512);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, vsc[g]));
            }
            out[m] += (dx * y.d) * (float)_mm512_reduce_add_epi32(acc) - (dminx * y.d) * (float)sum_m;
        }
    }
}

template <int MAX_M>
static inline void vec_dot_multi_q5_k(int k, const block_q5_K* __restrict__ x,
                                      const block_q8_K* const* __restrict__ ys, int M, float* out) {
    const int nb = k / QK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i bit16    = _mm256_set1_epi8(16);
    for (int m = 0; m < M; ++m) out[m] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float dx    = fp16_to_fp32(x[i].d);
        const float dminx = fp16_to_fp32(x[i].dmin);
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) get_scale_min_k4(j, x[i].scales, &sc[j], &mn[j]);

        __m512i q512[4], vsc[4];
        const uint8_t* qs = x[i].qs;
        const __m256i qh  = _mm256_loadu_si256((const __m256i*)x[i].qh);
        uint8_t u1 = 1, u2 = 2;
        for (int g = 0; g < 4; ++g) {
            __m256i q256 = _mm256_loadu_si256((const __m256i*)(qs + g * 32));
            __m256i qlo  = _mm256_and_si256(q256, low_mask);
            __m256i qhi  = _mm256_and_si256(_mm256_srli_epi16(q256, 4), low_mask);
            __mmask32 m1 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)u1));
            __mmask32 m2 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)u2));
            qlo = _mm256_mask_add_epi8(qlo, m1, qlo, bit16);
            qhi = _mm256_mask_add_epi8(qhi, m2, qhi, bit16);
            q512[g] = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
            vsc[g]  = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int32_t)sc[2*g])),
                                         _mm256_set1_epi32((int32_t)sc[2*g+1]), 1);
            u1 <<= 2; u2 <<= 2;
        }

        for (int m = 0; m < M; ++m) {
            const block_q8_K& y = ys[m][i];
            int32_t sum_m = 0;
            for (int j = 0; j < 8; ++j)
                sum_m += (int32_t)mn[j] * ((int32_t)y.bsums[2*j] + (int32_t)y.bsums[2*j+1]);
            __m512i acc = _mm512_setzero_si512();
            for (int g = 0; g < 4; ++g) {
                __m512i y512 = _mm512_loadu_si512((const void*)(y.qs + g * 64));
                __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512[g], y512);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, vsc[g]));
            }
            out[m] += (dx * y.d) * (float)_mm512_reduce_add_epi32(acc) - (dminx * y.d) * (float)sum_m;
        }
    }
}

template <int MAX_M>
static inline void vec_dot_multi_q6_k(int k, const block_q6_K* __restrict__ x,
                                      const block_q8_K* const* __restrict__ ys, int M, float* out) {
    const int nb = k / QK_K;
    const __m256i low4  = _mm256_set1_epi8(0x0F);
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    for (int m = 0; m < M; ++m) out[m] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t*  sc = x[i].scales;

        __m512i q512[4], s512[4];
        for (int n = 0; n < 2; ++n) {
            const uint8_t* qln = ql + n*64;
            const uint8_t* qhn = qh + n*32;
            const int8_t*  scn = sc + n*8;
            __m256i ql0 = _mm256_loadu_si256((const __m256i*)(qln +  0));
            __m256i ql1 = _mm256_loadu_si256((const __m256i*)(qln + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i*)(qhn));
            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, low4), _mm256_slli_epi16(_mm256_and_si256(qhv, mask2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, low4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), low4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask2), 4));
            __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), low4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask2), 4));
            q512[n*2 + 0] = _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1);
            q512[n*2 + 1] = _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1);
            s512[n*2 + 0] = _mm512_set_epi32(scn[3],scn[3],scn[3],scn[3], scn[2],scn[2],scn[2],scn[2],
                                             scn[1],scn[1],scn[1],scn[1], scn[0],scn[0],scn[0],scn[0]);
            s512[n*2 + 1] = _mm512_set_epi32(scn[7],scn[7],scn[7],scn[7], scn[6],scn[6],scn[6],scn[6],
                                             scn[5],scn[5],scn[5],scn[5], scn[4],scn[4],scn[4],scn[4]);
        }

        for (int m = 0; m < M; ++m) {
            const block_q8_K& y = ys[m][i];
            int32_t sum_off = 0;
            for (int is = 0; is < 16; ++is) sum_off += (int32_t)sc[is] * (int32_t)y.bsums[is];
            __m512i acc = _mm512_setzero_si512();
            for (int g = 0; g < 4; ++g) {
                __m512i y512 = _mm512_loadu_si512((const void*)(y.qs + g * 64));
                __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512[g], y512);
                acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(prod, s512[g]));
            }
            out[m] += (dx * y.d) * (float)(_mm512_reduce_add_epi32(acc) - 32 * sum_off);
        }
    }
}

static inline void vec_dot_multi_dispatch(GGMLType t, int k, const uint8_t* row_ptr,
                                          const block_q8_K* const* ys, int M, float* out) {
    if (M == 1) { out[0] = vec_dot_dispatch(t, k, row_ptr, ys[0]); return; }
    switch (t) {
        case GGMLType::Q4_K:    vec_dot_multi_q4_k<16>(k, (const block_q4_K*)row_ptr, ys, M, out); break;
        case GGMLType::Q5_K:    vec_dot_multi_q5_k<16>(k, (const block_q5_K*)row_ptr, ys, M, out); break;
        case GGMLType::Q6_K:    vec_dot_multi_q6_k<16>(k, (const block_q6_K*)row_ptr, ys, M, out); break;
        case GGMLType::IQ2_XXS: vec_dot_multi_iq_generic<block_iq2_xxs, unpack_block_iq2_xxs, 8>(k, (const block_iq2_xxs*)row_ptr, ys, M, out); break;
        case GGMLType::IQ2_XS:  vec_dot_multi_iq_generic<block_iq2_xs,  unpack_block_iq2_xs,  8>(k, (const block_iq2_xs*)row_ptr,  ys, M, out); break;
        case GGMLType::IQ2_S:   vec_dot_multi_iq_generic<block_iq2_s,   unpack_block_iq2_s,   8>(k, (const block_iq2_s*)row_ptr,   ys, M, out); break;
        case GGMLType::IQ3_XXS: vec_dot_multi_iq_generic<block_iq3_xxs, unpack_block_iq3_xxs, 4>(k, (const block_iq3_xxs*)row_ptr, ys, M, out); break;
        case GGMLType::IQ3_S:   vec_dot_multi_iq_generic<block_iq3_s,   unpack_block_iq3_s,   1>(k, (const block_iq3_s*)row_ptr,   ys, M, out); break;
        case GGMLType::IQ1_S:   vec_dot_multi_iq1_s(k, (const block_iq1_s*)row_ptr, ys, M, out); break;
        case GGMLType::IQ1_M:   vec_dot_multi_iq1_m(k, (const block_iq1_m*)row_ptr, ys, M, out); break;
        case GGMLType::IQ4_XS:  vec_dot_multi_iq4_xs(k, (const block_iq4_xs*)row_ptr, ys, M, out); break;
        default: for (int m = 0; m < M; ++m) out[m] = 0.0f; break;
    }
}

void CpuPool::run_moe_batch(
    const float* x_in,
    float* out,
    int B,
    const CpuExpertTask* tasks,
    int n_tasks,
    int n_embd,
    int n_ff) {
    if (n_tasks <= 0) {
        std::memset(out, 0, (size_t)B * n_embd * sizeof(float));
        return;
    }
    if (B == 1) {
        run_moe_single(x_in, out, tasks, n_tasks, n_embd, n_ff);
        return;
    }

    task_order_.resize(n_tasks);
    for (int i = 0; i < n_tasks; ++i) task_order_[i] = i;
    std::sort(task_order_.begin(), task_order_.end(), [&](int a, int b) {
        return tasks[a].gate_ptr < tasks[b].gate_ptr;
    });

    grp_buf_.clear();
    grp_toks_.resize(n_tasks);
    grp_wts_.resize(n_tasks);
    for (int i = 0; i < n_tasks; ) {
        const auto& t0 = tasks[task_order_[i]];
        int j = i;
        while (j < n_tasks && tasks[task_order_[j]].gate_ptr == t0.gate_ptr) {
            grp_toks_[j] = tasks[task_order_[j]].tok_idx;
            grp_wts_[j]  = tasks[task_order_[j]].weight;
            ++j;
        }
        grp_buf_.push_back({t0.gate_ptr, t0.up_ptr, t0.down_ptr, t0.gu_type, t0.down_type, i, j - i});
        i = j;
    }

    const int n_groups = (int)grp_buf_.size();
    const int nb_embd  = n_embd / QK_K;
    const int nb_ff    = n_ff / QK_K;

    if ((int)x_q8k_.size() < B * nb_embd)       x_q8k_.resize((size_t)B * nb_embd);
    if ((int)h_buf_.size() < n_tasks * n_ff)    h_buf_.resize((size_t)n_tasks * n_ff);
    if ((int)h_q8k_.size() < n_tasks * nb_ff)   h_q8k_.resize((size_t)n_tasks * nb_ff);

    if (B <= 4) {
        for (int b = 0; b < B; ++b) {
            quantize_row_q8_k(x_in + (size_t)b * n_embd, x_q8k_.data() + (size_t)b * nb_embd, n_embd);
        }
    } else {
        parallel_for([&](int tid, int nth) {
            for (int b = tid; b < B; b += nth) {
                quantize_row_q8_k(x_in + (size_t)b * n_embd, x_q8k_.data() + (size_t)b * nb_embd, n_embd);
            }
        });
    }

    // Gate + Up + SiLU: unpacks each weight row ONCE across chunks of up to 16 tokens!
    const int total_gu_rows = n_groups * n_ff;
    parallel_for([&](int tid, int nth) {
        int r0 = (total_gu_rows * tid) / nth;
        int r1 = (total_gu_rows * (tid + 1)) / nth;
        const block_q8_K* yptrs[16];
        float gvals[16], uvals[16];
        for (int idx = r0; idx < r1; ++idx) {
            int gi = idx / n_ff;
            int r  = idx - gi * n_ff;
            const auto& eg = grp_buf_[gi];
            const size_t rb = ggml_row_bytes(eg.gu_type, n_embd);
            const uint8_t* gp = (const uint8_t*)eg.gate_ptr + (size_t)r * rb;
            const uint8_t* up = (const uint8_t*)eg.up_ptr   + (size_t)r * rb;
            if (r + 2 < n_ff) {
                _mm_prefetch((const char*)(gp + 2 * rb), _MM_HINT_T0);
                _mm_prefetch((const char*)(up + 2 * rb), _MM_HINT_T0);
            }
            for (int k0 = 0; k0 < eg.count; k0 += 16) {
                int kc = std::min(16, eg.count - k0);
                for (int k = 0; k < kc; ++k) yptrs[k] = x_q8k_.data() + (size_t)grp_toks_[eg.start + k0 + k] * nb_embd;
                vec_dot_multi_dispatch(eg.gu_type, n_embd, gp, yptrs, kc, gvals);
                vec_dot_multi_dispatch(eg.gu_type, n_embd, up, yptrs, kc, uvals);
                for (int k = 0; k < kc; ++k) {
                    h_buf_[(size_t)(eg.start + k0 + k) * n_ff + r] = silu_f32(gvals[k]) * uvals[k];
                }
            }
        }
    });

    if (n_tasks <= 16) {
        for (int p = 0; p < n_tasks; ++p) {
            quantize_row_q8_k(h_buf_.data() + (size_t)p * n_ff, h_q8k_.data() + (size_t)p * nb_ff, n_ff);
        }
    } else {
        parallel_for([&](int tid, int nth) {
            for (int p = tid; p < n_tasks; p += nth) {
                quantize_row_q8_k(h_buf_.data() + (size_t)p * n_ff, h_q8k_.data() + (size_t)p * nb_ff, n_ff);
            }
        });
    }

    // Down: unpacks each weight row ONCE across chunks of up to 16 tokens!
    parallel_for([&](int tid, int nth) {
        int r0 = (n_embd * tid) / nth;
        int r1 = (n_embd * (tid + 1)) / nth;
        for (int b = 0; b < B; ++b) {
            float* ob = out + (size_t)b * n_embd;
            for (int r = r0; r < r1; ++r) ob[r] = 0.0f;
        }
        const block_q8_K* hptrs[16];
        float dvals[16];
        for (int gi = 0; gi < n_groups; ++gi) {
            const auto& eg = grp_buf_[gi];
            const size_t rb = ggml_row_bytes(eg.down_type, n_ff);
            const uint8_t* dp_base = (const uint8_t*)eg.down_ptr;
            for (int r = r0; r < r1; ++r) {
                const uint8_t* dp = dp_base + (size_t)r * rb;
                if (r + 4 < r1) {
                    _mm_prefetch((const char*)(dp + 4 * rb), _MM_HINT_T0);
                }
                for (int k0 = 0; k0 < eg.count; k0 += 16) {
                    int kc = std::min(16, eg.count - k0);
                    for (int k = 0; k < kc; ++k) hptrs[k] = h_q8k_.data() + (size_t)(eg.start + k0 + k) * nb_ff;
                    vec_dot_multi_dispatch(eg.down_type, n_ff, dp, hptrs, kc, dvals);
                    for (int k = 0; k < kc; ++k) {
                        int p = eg.start + k0 + k;
                        out[(size_t)grp_toks_[p] * n_embd + r] += grp_wts_[p] * dvals[k];
                    }
                }
            }
        }
    });
}

} // namespace rq
