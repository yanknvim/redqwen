#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>

namespace rq {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    IQ1_M   = 29,
    BF16    = 30,
    // Internal load-time repacked K-quant formats (16-byte aligned, pre-expanded fp16 d*sc / dmin*m)
    Q4_K_RPK = 128,
    Q5_K_RPK = 129,
};

constexpr int QK8_0  = 32;
constexpr int QK4_NL = 32;
constexpr int QK_K   = 256;
constexpr int K_SCALE_SIZE = 12;

#pragma pack(push, 1)
struct block_q8_0 {
    uint16_t d;          // fp16
    int8_t   qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size");

struct block_q4_K {
    uint16_t d;          // fp16
    uint16_t dmin;       // fp16
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");

struct block_q5_K {
    uint16_t d;          // fp16
    uint16_t dmin;       // fp16
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qh[QK_K / 8];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size");

struct block_q6_K {
    uint8_t  ql[QK_K / 2];
    uint8_t  qh[QK_K / 4];
    int8_t   scales[QK_K / 16];
    uint16_t d;          // fp16
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");

struct block_q8_K {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
};
static_assert(sizeof(block_q8_K) == 292, "block_q8_K size");

struct block_iq4_nl {
    uint16_t d;          // fp16
    uint8_t  qs[QK4_NL / 2];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl size");

struct block_iq2_xxs {
    uint16_t d;          // fp16
    uint16_t qs[QK_K / 8];
};
static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs size");

struct block_iq2_xs {
    uint16_t d;          // fp16
    uint16_t qs[QK_K / 8];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs size");

struct block_iq2_s {
    uint16_t d;          // fp16
    uint8_t  qs[QK_K / 4];
    uint8_t  qh[QK_K / 32];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s size");

struct block_iq3_xxs {
    uint16_t d;          // fp16
    uint8_t  qs[3 * QK_K / 8];
};
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs size");

struct block_iq3_s {
    uint16_t d;          // fp16
    uint8_t  qs[QK_K / 4];
    uint8_t  qh[QK_K / 32];
    uint8_t  signs[QK_K / 8];
    uint8_t  scales[QK_K / 64];
};
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s size");

struct block_iq1_s {
    uint16_t d;          // fp16
    uint8_t  qs[QK_K / 8];
    uint16_t qh[QK_K / 32];
};
static_assert(sizeof(block_iq1_s) == 50, "block_iq1_s size");

struct block_iq1_m {
    uint8_t  qs[QK_K / 8];
    uint8_t  qh[QK_K / 16];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(block_iq1_m) == 56, "block_iq1_m size");

struct block_iq4_xs {
    uint16_t d;          // fp16
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs size");

struct block_q4_K_rpk {
    uint16_t dm[16];       // 8 pairs of (fp16(d*sc[j]), fp16(dmin*m[j])) = 32 B
    uint8_t  qs[QK_K / 2]; // 128 B
};
static_assert(sizeof(block_q4_K_rpk) == 160, "block_q4_K_rpk size");

struct block_q5_K_rpk {
    uint16_t dm[16];       // 8 pairs of (fp16(d*sc[j]), fp16(dmin*m[j])) = 32 B
    uint8_t  qh[QK_K / 8]; // 32 B
    uint8_t  qs[QK_K / 2]; // 128 B
};
static_assert(sizeof(block_q5_K_rpk) == 192, "block_q5_K_rpk size");
#pragma pack(pop)

// ============================================================================
// TurboQuant KV Cache Formats (head_dim = 256, Wave32 coalesced: 32 lanes x 8)
// ============================================================================
enum class KvCacheType : uint8_t {
    Q8_0 = 0, // Legacy 8.5-bit Q8_0 (272 B/vec)
    TQ4  = 1, // TurboQuant 4-bit: K = 3-bit MSE + 1-bit QJL (132 B/vec), V = 4-bit MSE (132 B/vec)
    TQ3  = 2, // TurboQuant 3-bit: K = 2-bit MSE + 1-bit QJL (100 B/vec), V = 3-bit MSE (100 B/vec)
};

// Naturally aligned structs (no pack(1) so HIP emits 32-bit/16-bit coalesced global loads)
struct block_tq4_k {
    uint16_t gamma;       // fp16 ||k||_2
    uint16_t rho;         // fp16 ||r||_2 (residual norm after 3-bit MSE)
    uint32_t packed[32];  // per lane: bits [0..23] = 8x 3-bit sign-mag MSE idx, bits [24..31] = 8x 1-bit QJL signs
};
static_assert(sizeof(block_tq4_k) == 132, "block_tq4_k size");

struct block_tq4_v {
    uint16_t gamma;       // fp16 ||v||_2
    uint16_t pad;
    uint32_t packed[32];  // per lane: 8x 4-bit sign-mag MSE idx
};
static_assert(sizeof(block_tq4_v) == 132, "block_tq4_v size");

struct block_tq3_k {
    uint16_t gamma;       // fp16 ||k||_2
    uint16_t rho;         // fp16 ||r||_2 (residual norm after 2-bit MSE)
    uint16_t mse[32];     // per lane: 8x 2-bit sign-mag MSE idx
    uint8_t  qjl[32];     // per lane: 8x 1-bit QJL signs
};
static_assert(sizeof(block_tq3_k) == 100, "block_tq3_k size");

struct block_tq3_v {
    uint16_t gamma;       // fp16 ||v||_2
    uint16_t pad;
    uint16_t lo[32];      // per lane: 8x 2-bit magnitude idx (0..3)
    uint8_t  hi[32];      // per lane: 8x 1-bit sign (1=+, 0=-)
};
static_assert(sizeof(block_tq3_v) == 100, "block_tq3_v size");

static inline size_t kv_cache_k_vec_bytes(KvCacheType t) {
    switch (t) {
        case KvCacheType::Q8_0: return 8 * sizeof(block_q8_0); // 272 B
        case KvCacheType::TQ4:  return sizeof(block_tq4_k);    // 132 B
        case KvCacheType::TQ3:  return sizeof(block_tq3_k);    // 100 B
    }
    return 8 * sizeof(block_q8_0);
}

static inline size_t kv_cache_v_vec_bytes(KvCacheType t) {
    switch (t) {
        case KvCacheType::Q8_0: return 8 * sizeof(block_q8_0); // 272 B
        case KvCacheType::TQ4:  return sizeof(block_tq4_v);    // 132 B
        case KvCacheType::TQ3:  return sizeof(block_tq3_v);    // 100 B
    }
    return 8 * sizeof(block_q8_0);
}

static inline const char* kv_cache_type_name(KvCacheType t) {
    switch (t) {
        case KvCacheType::Q8_0: return "q8_0";
        case KvCacheType::TQ4:  return "tq4";
        case KvCacheType::TQ3:  return "tq3";
    }
    return "q8_0";
}

static inline bool parse_kv_cache_type(const char* s, KvCacheType& out) {
    if (!s) return false;
    if (std::strcmp(s, "q8_0") == 0 || std::strcmp(s, "q8") == 0) { out = KvCacheType::Q8_0; return true; }
    if (std::strcmp(s, "tq4") == 0  || std::strcmp(s, "turboquant4") == 0) { out = KvCacheType::TQ4; return true; }
    if (std::strcmp(s, "tq3") == 0  || std::strcmp(s, "turboquant3") == 0) { out = KvCacheType::TQ3; return true; }
    return false;
}

static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            out = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t half_m = (mant + round_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t half_m = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (half_m & 0x00800000u) {
        half_m = 0;
        ++exp;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (half_m >> 13));
}

static inline void quantize_f32_to_q8_0(const float* src, block_q8_0* dst, size_t n_elems) {
    const size_t nb = n_elems / QK8_0;
    for (size_t b = 0; b < nb; ++b) {
        const float* x = src + b * QK8_0;
        float amax = 0.0f;
        for (int i = 0; i < QK8_0; ++i) {
            float av = std::fabs(x[i]);
            if (av > amax) amax = av;
        }
        const float d  = amax * (1.0f / 127.0f);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = fp32_to_fp16(d);
        for (int i = 0; i < QK8_0; ++i) {
            long v = std::lrintf(x[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            dst[b].qs[i] = (int8_t)v;
        }
    }
}

static inline void quantize_block_q6_K(const float* x, block_q6_K& blk) {
    float sub_s[16];
    float max_s = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        float amax = 0.0f;
        const float* xb = x + ib * 16;
        for (int j = 0; j < 16; ++j) {
            float av = std::fabs(xb[j]);
            if (av > amax) amax = av;
        }
        sub_s[ib] = amax * (1.0f / 31.0f);
        if (sub_s[ib] > max_s) max_s = sub_s[ib];
    }
    if (max_s == 0.0f) {
        std::memset(&blk, 0, sizeof(block_q6_K));
        return;
    }
    blk.d = fp32_to_fp16(max_s * (1.0f / 127.0f));
    float d = fp16_to_fp32(blk.d);
    if (d == 0.0f) {
        std::memset(&blk, 0, sizeof(block_q6_K));
        return;
    }
    float inv_d_super = 1.0f / d;
    uint8_t L[256];
    for (int ib = 0; ib < 16; ++ib) {
        int sc = (int)std::lrintf(sub_s[ib] * inv_d_super);
        if (sc > 127) sc = 127;
        if (sc < 0) sc = 0;
        blk.scales[ib] = (int8_t)sc;
        float eff_d = d * (float)sc;
        float inv_eff = (eff_d > 0.0f) ? (1.0f / eff_d) : 0.0f;
        const float* xb = x + ib * 16;
        for (int j = 0; j < 16; ++j) {
            int q = (int)std::lrintf(xb[j] * inv_eff);
            if (q > 31) q = 31;
            if (q < -32) q = -32;
            L[ib * 16 + j] = (uint8_t)(q + 32);
        }
    }
    for (int n = 0; n < 2; ++n) {
        const uint8_t* Ln = L + n * 128;
        uint8_t* ql = blk.ql + n * 64;
        uint8_t* qh = blk.qh + n * 32;
        for (int l = 0; l < 32; ++l) {
            uint8_t q1 = Ln[l +  0];
            uint8_t q2 = Ln[l + 32];
            uint8_t q3 = Ln[l + 64];
            uint8_t q4 = Ln[l + 96];
            ql[l +  0] = (uint8_t)((q1 & 0xFu) | ((q3 & 0xFu) << 4));
            ql[l + 32] = (uint8_t)((q2 & 0xFu) | ((q4 & 0xFu) << 4));
            qh[l]      = (uint8_t)(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                   (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
        }
    }
}

static inline void quantize_q8_0_to_q6_K(const block_q8_0* src, block_q6_K* dst, size_t n_elems) {
    const size_t nb_k = n_elems / QK_K;
    float tmp[QK_K];
    for (size_t bk = 0; bk < nb_k; ++bk) {
        const block_q8_0* s = src + bk * 8;
        for (int g = 0; g < 8; ++g) {
            float d = fp16_to_fp32(s[g].d);
            float* out = tmp + g * 32;
            for (int i = 0; i < 32; ++i) out[i] = d * (float)s[g].qs[i];
        }
        quantize_block_q6_K(tmp, dst[bk]);
    }
}

static inline void quantize_bf16_to_q6_K(const uint16_t* src, block_q6_K* dst, size_t n_elems) {
    const size_t nb_k = n_elems / QK_K;
    float tmp[QK_K];
    for (size_t bk = 0; bk < nb_k; ++bk) {
        const uint16_t* s = src + bk * QK_K;
        for (int i = 0; i < QK_K; ++i) tmp[i] = bf16_to_fp32(s[i]);
        quantize_block_q6_K(tmp, dst[bk]);
    }
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static inline void quantize_q4_K_to_q6_K(const block_q4_K* src, block_q6_K* dst, size_t n_blocks) {
    float tmp[QK_K];
    for (size_t bk = 0; bk < n_blocks; ++bk) {
        const block_q4_K& b = src[bk];
        float d = fp16_to_fp32(b.d);
        float dmin = fp16_to_fp32(b.dmin);
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * g,     b.scales, &sc1, &m1);
            get_scale_min_k4(2 * g + 1, b.scales, &sc2, &m2);
            float d1 = d * sc1, mn1 = dmin * m1;
            float d2 = d * sc2, mn2 = dmin * m2;
            const uint8_t* qs = b.qs + g * 32;
            for (int l = 0; l < 32; ++l) {
                tmp[g * 64 + l]      = d1 * (float)(qs[l] & 0xF) - mn1;
                tmp[g * 64 + 32 + l] = d2 * (float)(qs[l] >> 4)  - mn2;
            }
        }
        quantize_block_q6_K(tmp, dst[bk]);
    }
}

static inline void repack_q4_K(const block_q4_K* src, block_q4_K_rpk* dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        float d = fp16_to_fp32(src[b].d);
        float dmin = fp16_to_fp32(src[b].dmin);
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            get_scale_min_k4(j, src[b].scales, &sc, &m);
            dst[b].dm[2 * j + 0] = fp32_to_fp16(d * (float)sc);
            dst[b].dm[2 * j + 1] = fp32_to_fp16(dmin * (float)m);
        }
        std::memcpy(dst[b].qs, src[b].qs, sizeof(src[b].qs));
    }
}

static inline void repack_q5_K(const block_q5_K* src, block_q5_K_rpk* dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        float d = fp16_to_fp32(src[b].d);
        float dmin = fp16_to_fp32(src[b].dmin);
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            get_scale_min_k4(j, src[b].scales, &sc, &m);
            dst[b].dm[2 * j + 0] = fp32_to_fp16(d * (float)sc);
            dst[b].dm[2 * j + 1] = fp32_to_fp16(dmin * (float)m);
        }
        std::memcpy(dst[b].qh, src[b].qh, sizeof(src[b].qh));
        std::memcpy(dst[b].qs, src[b].qs, sizeof(src[b].qs));
    }
}

static inline size_t ggml_type_block_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:    return 1;
        case GGMLType::F16:    return 1;
        case GGMLType::BF16:   return 1;
        case GGMLType::Q8_0:   return QK8_0;
        case GGMLType::IQ4_NL: return QK4_NL;
        case GGMLType::Q4_K:    return QK_K;
        case GGMLType::Q5_K:    return QK_K;
        case GGMLType::Q6_K:    return QK_K;
        case GGMLType::Q8_K:    return QK_K;
        case GGMLType::IQ2_XXS: return QK_K;
        case GGMLType::IQ2_XS:  return QK_K;
        case GGMLType::IQ2_S:   return QK_K;
        case GGMLType::IQ3_XXS: return QK_K;
        case GGMLType::IQ3_S:   return QK_K;
        case GGMLType::IQ1_S:   return QK_K;
        case GGMLType::IQ1_M:    return QK_K;
        case GGMLType::IQ4_XS:   return QK_K;
        case GGMLType::Q4_K_RPK: return QK_K;
        case GGMLType::Q5_K_RPK: return QK_K;
        default: return 0;
    }
}

static inline size_t ggml_type_byte_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return 4;
        case GGMLType::F16:     return 2;
        case GGMLType::BF16:    return 2;
        case GGMLType::Q8_0:    return sizeof(block_q8_0);
        case GGMLType::IQ4_NL:  return sizeof(block_iq4_nl);
        case GGMLType::Q4_K:    return sizeof(block_q4_K);
        case GGMLType::Q5_K:    return sizeof(block_q5_K);
        case GGMLType::Q6_K:    return sizeof(block_q6_K);
        case GGMLType::Q8_K:    return sizeof(block_q8_K);
        case GGMLType::IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGMLType::IQ2_XS:  return sizeof(block_iq2_xs);
        case GGMLType::IQ2_S:   return sizeof(block_iq2_s);
        case GGMLType::IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGMLType::IQ3_S:   return sizeof(block_iq3_s);
        case GGMLType::IQ1_S:   return sizeof(block_iq1_s);
        case GGMLType::IQ1_M:    return sizeof(block_iq1_m);
        case GGMLType::IQ4_XS:   return sizeof(block_iq4_xs);
        case GGMLType::Q4_K_RPK: return sizeof(block_q4_K_rpk);
        case GGMLType::Q5_K_RPK: return sizeof(block_q5_K_rpk);
        default: return 0;
    }
}

static inline size_t ggml_row_bytes(GGMLType t, size_t n_elem) {
    return (n_elem / ggml_type_block_size(t)) * ggml_type_byte_size(t);
}

static inline const char* ggml_type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return "F32";
        case GGMLType::F16:     return "F16";
        case GGMLType::BF16:    return "BF16";
        case GGMLType::Q8_0:    return "Q8_0";
        case GGMLType::IQ4_NL:  return "IQ4_NL";
        case GGMLType::Q4_K:    return "Q4_K";
        case GGMLType::Q5_K:    return "Q5_K";
        case GGMLType::Q6_K:    return "Q6_K";
        case GGMLType::Q8_K:    return "Q8_K";
        case GGMLType::IQ2_XXS: return "IQ2_XXS";
        case GGMLType::IQ2_XS:  return "IQ2_XS";
        case GGMLType::IQ2_S:   return "IQ2_S";
        case GGMLType::IQ3_XXS: return "IQ3_XXS";
        case GGMLType::IQ3_S:   return "IQ3_S";
        case GGMLType::IQ1_S:   return "IQ1_S";
        case GGMLType::IQ1_M:    return "IQ1_M";
        case GGMLType::IQ4_XS:   return "IQ4_XS";
        case GGMLType::Q4_K_RPK: return "Q4_K_RPK";
        case GGMLType::Q5_K_RPK: return "Q5_K_RPK";
        default: return "UNKNOWN";
    }
}

} // namespace rq
