#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include "../src/quant.hpp"

struct block_q8_1 {
    __half d;
    __half s;
    int8_t qs[32];
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__global__ void k_quant_q8_1(const float* __restrict__ x, block_q8_1* __restrict__ y, int K, int B) {
    int blk = blockIdx.x; // B * (K/32)
    int lane = threadIdx.x;
    float v = x[blk * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float d = amax / 127.0f;
    float id = (amax > 0.f) ? (127.0f / amax) : 0.f;
    int q = max(-127, min(127, __float2int_rn(v * id)));
    y[blk].qs[lane] = (int8_t)q;
    if (lane == 0) { y[blk].d = __float2half(d); y[blk].s = __float2half(0.f); }
}

template <int MAX_B>
__global__ void k_gemv_q8_sdot4(const rq::block_q8_0* __restrict__ W, const block_q8_1* __restrict__ X,
                                float* __restrict__ Y, int M, int K, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + warp;
    if (row >= M) return;

    const int nb = K / 32;
    const rq::block_q8_0* wrow = W + (size_t)row * nb;
    // 4 lanes per block_q8_0 (8 int8 weights = 2x int32 = 2x sdot4 per lane!) -> 8 blocks/step!
    const int blk_in_step = lane >> 2; // 0..7
    const int e0 = (lane & 3) * 8;

    float acc[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) acc[t] = 0.0f;

    for (int b = blk_in_step; b < nb; b += 8) {
        const rq::block_q8_0* wb = wrow + b;
        __half wdh; memcpy(&wdh, &wb->d, 2);
        float wd = __half2float(wdh);
        int32_t w0, w1;
        memcpy(&w0, wb->qs + e0, 4);
        memcpy(&w1, wb->qs + e0 + 4, 4);
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const block_q8_1* xb = X + (size_t)t * nb + b;
                int32_t x0, x1;
                memcpy(&x0, xb->qs + e0, 4);
                memcpy(&x1, xb->qs + e0 + 4, 4);
                int32_t dp = __builtin_amdgcn_sudot4(true, w0, true, x0, 0, false);
                dp = __builtin_amdgcn_sudot4(true, w1, true, x1, dp, false);
                acc[t] = fmaf(wd * __half2float(xb->d), (float)dp, acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float s = warp_sum(acc[t]);
            if (lane == 0) Y[(size_t)t * M + row] = s;
        }
    }
}

int main() {
    hipSetDevice(0);
    hipStream_t st; hipStreamCreate(&st);
    int M = 12288, K = 2048;
    void* W; hipMalloc(&W, (size_t)M * (K/32) * sizeof(rq::block_q8_0));
    float *X, *Y; hipMalloc(&X, 4*K*4); hipMalloc(&Y, 4*M*4);
    block_q8_1* Xq; hipMalloc(&Xq, 4*(K/32)*sizeof(block_q8_1));
    hipMemset(W, 1, (size_t)M*(K/32)*34); hipMemset(X, 1, 4*K*4);

    for (int B : {1, 4}) {
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        auto run = [&]() {
            k_quant_q8_1<<<B*(K/32), 32, 0, st>>>(X, Xq, K, B);
            if (B==1) k_gemv_q8_sdot4<1><<<(M+3)/4, 128, 0, st>>>((rq::block_q8_0*)W, Xq, Y, M, K, 1);
            else      k_gemv_q8_sdot4<4><<<(M+3)/4, 128, 0, st>>>((rq::block_q8_0*)W, Xq, Y, M, K, 4);
        };
        run(); hipStreamSynchronize(st);
        hipEventRecord(e0, st);
        for (int i=0;i<200;++i) run();
        hipEventRecord(e1, st); hipEventSynchronize(e1);
        float ms=0; hipEventElapsedTime(&ms, e0, e1);
        double us = ms*1000.0/200.0;
        double bw = ((double)M*(K/32)*34.0) / (us*1e-6) / 1e9;
        printf("Q8_0 x Q8_1 sdot4 [12288x2048] B=%d: %5.1f us (%.1f GB/s)\n", B, us, bw);
    }
    return 0;
}
