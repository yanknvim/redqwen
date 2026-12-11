#include "../src/gguf.hpp"
#include "../src/cpu_kernels.hpp"
#include "../src/hip_kernels.hpp"
#include <cstdio>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>

static double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    HIP_CHECK(hipSetDevice(0));
    rocblas_handle rb;
    ROCBLAS_CHECK(rocblas_create_handle(&rb));
    hipStream_t st;
    HIP_CHECK(hipStreamCreate(&st));

    rq::GGUFFile gguf;
    if (!gguf.load("/home/yank/gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")) return 1;

    void* d_scratch = nullptr;
    size_t scratch_bytes = 128ULL * 1024 * 1024;
    HIP_CHECK(hipMalloc(&d_scratch, scratch_bytes));

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    auto test_linear = [&](const char* tname, int M, int K, int B) {
        const auto& t = gguf.require_tensor(tname);
        size_t wbytes = rq::ggml_row_bytes(t.type, K) * M;
        void* d_w = nullptr;
        HIP_CHECK(hipMalloc(&d_w, wbytes));
        HIP_CHECK(hipMemcpy(d_w, t.data, wbytes, hipMemcpyHostToDevice));

        std::vector<float> hx(B * K), hy(B * M), href(B * M, 0.0f);
        for (float& v : hx) v = dist(rng);

        float *d_x, *d_y;
        HIP_CHECK(hipMalloc(&d_x, hx.size() * 4));
        HIP_CHECK(hipMalloc(&d_y, hy.size() * 4));
        HIP_CHECK(hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));

        // Warmup
        rq::hip_linear(rb, st, d_w, t.type, d_x, d_y, M, K, B, d_scratch, scratch_bytes);
        HIP_CHECK(hipStreamSynchronize(st));
        HIP_CHECK(hipMemcpy(hy.data(), d_y, hy.size() * 4, hipMemcpyDeviceToHost));

        // CPU ref on first 64 rows
        int check_m = std::min(M, 64);
        std::vector<float> w_row(K);
        size_t rb_w = rq::ggml_row_bytes(t.type, K);
        double sq_err = 0, sq_ref = 0;
        for (int r = 0; r < check_m; ++r) {
            const uint8_t* rp = t.data + (size_t)r * rb_w;
            if (t.type == rq::GGMLType::Q8_0) rq::dequant_row_q8_0((const rq::block_q8_0*)rp, w_row.data(), K);
            else if (t.type == rq::GGMLType::Q4_K) rq::dequant_row_q4_k((const rq::block_q4_K*)rp, w_row.data(), K);
            else if (t.type == rq::GGMLType::Q5_K) rq::dequant_row_q5_k((const rq::block_q5_K*)rp, w_row.data(), K);
            else if (t.type == rq::GGMLType::Q6_K) rq::dequant_row_q6_k((const rq::block_q6_K*)rp, w_row.data(), K);
            else if (t.type == rq::GGMLType::BF16) {
                const uint16_t* bp = (const uint16_t*)rp;
                for (int i = 0; i < K; ++i) w_row[i] = rq::bf16_to_fp32(bp[i]);
            } else if (t.type == rq::GGMLType::F32) {
                std::memcpy(w_row.data(), rp, K * 4);
            }
            for (int b = 0; b < std::min(B, 4); ++b) {
                double ref = 0.0;
                for (int i = 0; i < K; ++i) ref += (double)w_row[i] * hx[b * K + i];
                double err = hy[b * M + r] - ref;
                sq_err += err * err;
                sq_ref += ref * ref;
            }
        }
        double rel_l2 = std::sqrt(sq_err / (sq_ref + 1e-12));

        int iters = (B == 1) ? 200 : 50;
        double t0 = now_sec();
        for (int it = 0; it < iters; ++it) {
            rq::hip_linear(rb, st, d_w, t.type, d_x, d_y, M, K, B, d_scratch, scratch_bytes);
        }
        HIP_CHECK(hipStreamSynchronize(st));
        double dt = now_sec() - t0;
        double us = dt * 1e6 / iters;
        double bw = (double)wbytes * iters / dt / 1e9;
        double tflops = (2.0 * M * K * B * iters) / dt / 1e12;
        printf("  %-30s %-5s [%6d x %4d] B=%3d: rel_L2=%.6f  %7.1f us  (%5.1f GB/s, %5.2f TFLOPS)\n",
               tname, rq::ggml_type_name(t.type), M, K, B, rel_l2, us, bw, tflops);

        HIP_CHECK(hipFree(d_w));
        HIP_CHECK(hipFree(d_x));
        HIP_CHECK(hipFree(d_y));
    };

    printf("HIP Linear Accuracy & Throughput (RX 9070 XT gfx1201):\n");
    test_linear("blk.0.attn_qkv_gate.weight", 12288, 2048, 1);
    test_linear("blk.0.attn_qkv_gate.weight", 12288, 2048, 4);
    test_linear("blk.0.attn_qkv_gate.weight", 12288, 2048, 256);
    test_linear("blk.0.ffn_gate_exps.weight", 512, 2048, 1);
    test_linear("blk.0.ffn_down_exps.weight", 2048, 512, 1);
    test_linear("blk.24.ffn_down_exps.weight", 2048, 512, 1);
    test_linear("output.weight", 248320, 2048, 1);
    test_linear("output.weight", 248320, 2048, 4);
    test_linear("blk.1.ple_key.weight", 8192, 2048, 1);
    test_linear("blk.0.ffn_gate_inp.weight", 256, 2048, 1);

    HIP_CHECK(hipFree(d_scratch));
    HIP_CHECK(hipStreamDestroy(st));
    ROCBLAS_CHECK(rocblas_destroy_handle(rb));
    return 0;
}
