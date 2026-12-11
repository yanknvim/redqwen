// Same-shape, different-quant GEMV probe: isolates weight-decode cost.
#include "../src/hip_kernels.hpp"
#include <chrono>
#include <cstdio>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    HIP_CHECK(hipSetDevice(0));
    rocblas_handle rb; ROCBLAS_CHECK(rocblas_create_handle(&rb));
    hipStream_t st; HIP_CHECK(hipStreamCreate(&st));
    void* scratch = nullptr; HIP_CHECK(hipMalloc(&scratch, 256ULL << 20));

    struct Q { const char* n; rq::GGMLType t; };
    std::vector<Q> qs = {
        {"Q8_0", rq::GGMLType::Q8_0}, {"Q4_K", rq::GGMLType::Q4_K},
        {"Q4_K_R", rq::GGMLType::Q4_K_RPK}, {"Q5_K", rq::GGMLType::Q5_K},
        {"Q5_K_R", rq::GGMLType::Q5_K_RPK}, {"Q6_K", rq::GGMLType::Q6_K},
        {"IQ4_XS", rq::GGMLType::IQ4_XS},
    };
    struct S { int M, K; };
    std::vector<S> shapes = {{12288, 2048}, {2048, 4096}, {8192, 2048}, {4096, 2048}};
    for (auto& s : shapes) {
        printf("--- M=%d K=%d\n", s.M, s.K);
        for (auto& q : qs) {
            size_t wb = rq::ggml_row_bytes(q.t, s.K) * s.M;
            void* dW = nullptr; HIP_CHECK(hipMalloc(&dW, wb));
            HIP_CHECK(hipMemset(dW, 0x11, wb));
            float *dX, *dY;
            HIP_CHECK(hipMalloc(&dX, (size_t)8 * s.K * 4));
            HIP_CHECK(hipMalloc(&dY, (size_t)8 * s.M * 4));
            HIP_CHECK(hipMemset(dX, 0, (size_t)8 * s.K * 4));
            for (int B : {1, 4}) {
                rq::hip_linear(rb, st, dW, q.t, dX, dY, s.M, s.K, B, scratch, 256ULL << 20);
                HIP_CHECK(hipStreamSynchronize(st));
                int iters = 40;
                double t0 = now_ms();
                for (int i = 0; i < iters; ++i)
                    rq::hip_linear(rb, st, dW, q.t, dX, dY, s.M, s.K, B, scratch, 256ULL << 20);
                HIP_CHECK(hipStreamSynchronize(st));
                double ms = (now_ms() - t0) / iters;
                printf("  %-7s B=%d %7.3f ms %6.1f GB/s\n", q.n, B, ms, wb / ms / 1e6);
            }
            hipFree(dW); hipFree(dX); hipFree(dY);
        }
    }
    return 0;
}
