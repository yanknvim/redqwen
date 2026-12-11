// GEMV throughput probe: measures effective bytes/s of redqwen's decode kernels
// for the actual matrix shapes/types used by Qwen4-35B-A3B dense path.
#include "../src/hip_kernels.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
#include <random>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Case { const char* name; int M, K; rq::GGMLType type; };

int main() {
    HIP_CHECK(hipSetDevice(0));
    rocblas_handle rb; ROCBLAS_CHECK(rocblas_create_handle(&rb));
    hipStream_t st; HIP_CHECK(hipStreamCreate(&st));
    void* scratch = nullptr; size_t scratch_bytes = 256ULL << 20;
    HIP_CHECK(hipMalloc(&scratch, scratch_bytes));

    std::vector<Case> cases = {
        {"ssm_qkv_gate Q4_K   12288x2048", 12288, 2048, rq::GGMLType::Q4_K},
        {"ssm_out      Q6_K    2048x4096",  2048, 4096, rq::GGMLType::Q6_K},
        {"attn_qkv     IQ4_XS  8192x2048",  8192, 2048, rq::GGMLType::IQ4_XS},
        {"router       F32      256x2048",   256, 2048, rq::GGMLType::F32},
        {"shexp_down   Q8_0    2048x512",   2048,  512, rq::GGMLType::Q8_0},
        {"output_head  Q6_K  248320x2048", 248320, 2048, rq::GGMLType::Q6_K},
    };

    for (auto& c : cases) {
        size_t row_b = rq::ggml_row_bytes(c.type, c.K);
        size_t wbytes = row_b * c.M;
        if (wbytes > 3ULL * (1 << 30)) continue;
        void* dW = nullptr;
        HIP_CHECK(hipMalloc(&dW, wbytes));
        HIP_CHECK(hipMemset(dW, 0x11, wbytes));
        float *dX, *dY;
        HIP_CHECK(hipMalloc(&dX, (size_t)8 * c.K * 4));
        HIP_CHECK(hipMalloc(&dY, (size_t)8 * c.M * 4));
        HIP_CHECK(hipMemset(dX, 0, (size_t)8 * c.K * 4));
        for (int B : {1, 4}) {
            rq::hip_linear(rb, st, dW, c.type, dX, dY, c.M, c.K, B, scratch, scratch_bytes);
            HIP_CHECK(hipStreamSynchronize(st));
            int iters = wbytes > (1ULL << 30) ? 5 : 30;
            double t0 = now_ms();
            for (int i = 0; i < iters; ++i)
                rq::hip_linear(rb, st, dW, c.type, dX, dY, c.M, c.K, B, scratch, scratch_bytes);
            HIP_CHECK(hipStreamSynchronize(st));
            double ms = (now_ms() - t0) / iters;
            printf("%-36s B=%d  %8.3f ms  %7.1f GB/s  (%.1f %% of 480 GB/s)\n",
                   c.name, B, ms, wbytes / ms / 1e6, 100.0 * (wbytes / ms / 1e6) / 480.0);
        }
        hipFree(dW); hipFree(dX); hipFree(dY);
    }
    return 0;
}
