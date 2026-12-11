#include "../src/hip_kernels.hpp"
#include <cstdio>
#include <vector>

static float time_fn(hipStream_t st, int iters, auto fn) {
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    fn(); // warmup
    HIP_CHECK(hipStreamSynchronize(st));
    HIP_CHECK(hipEventRecord(e0, st));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(e1, st));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    return ms / iters; // ms per call
}

int main() {
    HIP_CHECK(hipSetDevice(0));
    hipStream_t st; HIP_CHECK(hipStreamCreate(&st));

    auto alloc = [](size_t b) { void* p; HIP_CHECK(hipMalloc(&p, b)); HIP_CHECK(hipMemset(p, 0, b)); return p; };
    float* x8192 = (float*)alloc(8 * 8192 * 4);
    float* x2048 = (float*)alloc(8 * 2048 * 4);
    float* y12k  = (float*)alloc(8 * 12288 * 4);
    float* lo    = (float*)alloc(8 * 260 * 4);
    float* inj   = (float*)alloc(8 * 4 * 4);
    float* gamma = (float*)alloc(8192 * 4);

    void* w_hc_di  = alloc(rq::ggml_row_bytes(rq::GGMLType::Q8_0, 8192) * 260);
    void* w_hc_up  = alloc(rq::ggml_row_bytes(rq::GGMLType::Q8_0, 256) * 8192);
    void* w_qkvz   = alloc(rq::ggml_row_bytes(rq::GGMLType::Q8_0, 2048) * 12288);
    void* w_ssm_o  = alloc(rq::ggml_row_bytes(rq::GGMLType::Q8_0, 4096) * 2048);
    void* w_ba     = alloc(rq::ggml_row_bytes(rq::GGMLType::Q8_0, 2048) * 64);
    void* w_router = alloc(256 * 2048 * 4);
    void* w_sh_g   = alloc(rq::ggml_row_bytes(rq::GGMLType::Q8_0, 2048) * 512);
    void* w_sh_u   = alloc(rq::ggml_row_bytes(rq::GGMLType::Q8_0, 2048) * 512);
    void* w_sh_d   = alloc(rq::ggml_row_bytes(rq::GGMLType::Q8_0, 512) * 2048);
    void* w_head   = alloc(rq::ggml_row_bytes(rq::GGMLType::Q6_K, 2048) * 248320);
    float* ssm_st  = (float*)alloc(32 * 128 * 128 * 4);
    float* conv_st = (float*)alloc(3 * 8192 * 4);
    float* conv_w  = (float*)alloc(4 * 8192 * 4);
    float* q_buf   = (float*)alloc(8 * 4096 * 4);
    float* k_buf   = (float*)alloc(8 * 4096 * 4);
    float* v_buf   = (float*)alloc(8 * 4096 * 4);
    float* g_buf   = (float*)alloc(8 * 32 * 4);
    float* b_buf   = (float*)alloc(8 * 32 * 4);

    for (int B : {1, 4}) {
        printf("\n=== Pure GPU Event Timing (B=%d, NO CPU sync!) ===\n", B);
        float t_hc_norm = time_fn(st, 200, [&](){ rq::hip_hc_norm(st, x8192, gamma, x8192, 2048, 4, B, 1e-6f); });
        float t_hc_di   = time_fn(st, 200, [&](){ rq::hip_linear(nullptr, st, w_hc_di, rq::GGMLType::Q8_0, x8192, lo, 260, 8192, B, nullptr, 0); });
        float t_hc_sp   = time_fn(st, 200, [&](){ rq::hip_hc_scale_silu_split(st, lo, lo, inj, 256, 4, B); });
        float t_hc_up   = time_fn(st, 200, [&](){ rq::hip_hc_up_pre_gated(st, w_hc_up, lo, x8192, x2048, 2048, 4, 256, B); });
        float t_hc_comb = time_fn(st, 200, [&](){ rq::hip_hc_combine(st, x8192, x2048, nullptr, inj, nullptr, 0, nullptr, 0, 2048, 4, B); });
        float hc_tot80  = 80 * (t_hc_norm + t_hc_di + t_hc_sp + t_hc_up + t_hc_comb);

        float t_qkvz    = time_fn(st, 200, [&](){ rq::hip_linear(nullptr, st, w_qkvz, rq::GGMLType::Q8_0, x2048, y12k, 12288, 2048, B, nullptr, 0); });
        float t_ba      = time_fn(st, 200, [&](){ rq::hip_linear(nullptr, st, w_ba, rq::GGMLType::Q8_0, x2048, g_buf, 64, 2048, B, nullptr, 0); });
        float t_sprep   = time_fn(st, 200, [&](){ rq::hip_ssm_prep(st, y12k, g_buf, conv_w, gamma, gamma, conv_st, nullptr, q_buf, k_buf, v_buf, g_buf, b_buf, B, 1e-6f); });
        float t_gdn     = time_fn(st, 200, [&](){ rq::hip_gdn_and_norm(st, q_buf, k_buf, v_buf, g_buf, b_buf, y12k, gamma, ssm_st, nullptr, q_buf, B, 1e-6f); });
        float t_ssmo    = time_fn(st, 200, [&](){ rq::hip_linear(nullptr, st, w_ssm_o, rq::GGMLType::Q8_0, q_buf, x2048, 2048, 4096, B, nullptr, 0); });
        float ssm_tot31 = 31 * (t_qkvz + t_ba + t_sprep + t_gdn + t_ssmo);

        float t_router  = time_fn(st, 200, [&](){ rq::hip_linear(nullptr, st, w_router, rq::GGMLType::F32, x2048, lo, 256, 2048, B, nullptr, 0); });
        float t_shexp   = time_fn(st, 200, [&](){ rq::hip_shexp_fused(st, x2048, w_sh_g, w_sh_u, w_sh_d, gamma, q_buf, inj, x2048, 2048, 512, B); });
        float t_head    = time_fn(st, 50,  [&](){ rq::hip_linear(nullptr, st, w_head, rq::GGMLType::Q6_K, x2048, y12k, 248320, 2048, B, nullptr, 0); });

        printf("  HC x80    = %5.2f ms (norm=%.1fus di=%.1fus sp=%.1fus up=%.1fus comb=%.1fus)\n",
               hc_tot80, t_hc_norm*1e3, t_hc_di*1e3, t_hc_sp*1e3, t_hc_up*1e3, t_hc_comb*1e3);
        printf("  SSM x31   = %5.2f ms (qkvz=%.1fus ba=%.1fus prep=%.1fus gdn=%.1fus out=%.1fus)\n",
               ssm_tot31, t_qkvz*1e3, t_ba*1e3, t_sprep*1e3, t_gdn*1e3, t_ssmo*1e3);
        printf("  Router x40= %5.2f ms (%.1fus/layer)\n", 40 * t_router, t_router*1e3);
        printf("  Shexp x40 = %5.2f ms (%.1fus/layer)\n", 40 * t_shexp, t_shexp*1e3);
        printf("  Head x1   = %5.2f ms\n", t_head);
        printf("  TOTAL DENSE (excl QSA+MoE) = %.2f ms\n", hc_tot80 + ssm_tot31 + 40*t_router + 40*t_shexp + t_head);
    }
    return 0;
}
