#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>
#include <immintrin.h>

#define HIP_CHECK(cmd) do { hipError_t e = (cmd); if (e != hipSuccess) { fprintf(stderr, "HIP err %d (%s) at %d\n", e, hipGetErrorString(e), __LINE__); exit(1); } } while(0)
static double now_sec() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__global__ void stream_read(const float4* __restrict__ src, float* __restrict__ out, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f,0.f,0.f,0.f);
    for (size_t i = idx; i < n4; i += stride) { float4 v = src[i]; acc.x+=v.x; acc.y+=v.y; acc.z+=v.z; acc.w+=v.w; }
    if (idx < 256) out[idx] = acc.x+acc.y+acc.z+acc.w;
}

static double cpu_bw(const float* buf, size_t bytes, int nt, int iters) {
    size_t nf = bytes/4;
    std::vector<float> sink(nt, 0.f);
    double t0 = now_sec();
    for (int it = 0; it < iters; ++it) {
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t) {
            size_t b = (nf*t/nt)&~15ULL, e = (nf*(t+1)/nt)&~15ULL;
            th.emplace_back([&, t, b, e]() {
                __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
                for (const float* p = buf+b; p+64 <= buf+e; p+=64) {
                    a0=_mm512_add_ps(a0,_mm512_loadu_ps(p)); a1=_mm512_add_ps(a1,_mm512_loadu_ps(p+16));
                    a2=_mm512_add_ps(a2,_mm512_loadu_ps(p+32)); a3=_mm512_add_ps(a3,_mm512_loadu_ps(p+48));
                }
                sink[t] += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3)));
            });
        }
        for (auto& x : th) x.join();
    }
    return (double)bytes*iters/(now_sec()-t0)/1e9;
}

int main() {
    HIP_CHECK(hipSetDevice(0));
    const size_t N = 256ULL*1024*1024;
    float* d_out; HIP_CHECK(hipMalloc(&d_out, 1024));

    // Normal aligned_alloc
    void* p_norm = aligned_alloc(2*1024*1024, N);
    memset(p_norm, 1, N);
    printf("Normal RAM CPU 8t:               %.1f GB/s\n", cpu_bw((float*)p_norm, N, 8, 8));

    // hipHostRegister on normal RAM
    HIP_CHECK(hipHostRegister(p_norm, N, hipHostRegisterMapped));
    void* d_reg = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(&d_reg, p_norm, 0));
    stream_read<<<512,256>>>((float4*)d_reg, d_out, N/16);
    HIP_CHECK(hipDeviceSynchronize());
    double t0 = now_sec();
    for (int i=0;i<10;++i) stream_read<<<512,256>>>((float4*)d_reg, d_out, N/16);
    HIP_CHECK(hipDeviceSynchronize());
    printf("hipHostRegister GPU ZC:          %.1f GB/s\n", (double)N*10/(now_sec()-t0)/1e9);
    printf("hipHostRegister CPU 8t:          %.1f GB/s\n", cpu_bw((float*)p_norm, N, 8, 8));

    // Check NonCoherent hipHostMalloc
    void* p_nc = nullptr;
    HIP_CHECK(hipHostMalloc(&p_nc, N, hipHostMallocMapped | hipHostMallocNonCoherent));
    memset(p_nc, 1, N);
    void* d_nc = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(&d_nc, p_nc, 0));
    stream_read<<<512,256>>>((float4*)d_nc, d_out, N/16);
    HIP_CHECK(hipDeviceSynchronize());
    t0 = now_sec();
    for (int i=0;i<10;++i) stream_read<<<512,256>>>((float4*)d_nc, d_out, N/16);
    HIP_CHECK(hipDeviceSynchronize());
    printf("NonCoherent GPU ZC:              %.1f GB/s\n", (double)N*10/(now_sec()-t0)/1e9);
    printf("NonCoherent CPU 8t:              %.1f GB/s\n", cpu_bw((float*)p_nc, N, 8, 8));

    // Simultaneous NonCoherent GPU ZC + hipHostRegister CPU 8t
    double gbw=0, cbw=0;
    std::thread ct([&](){ cbw = cpu_bw((float*)p_norm, N, 8, 8); });
    double gt0 = now_sec();
    for (int i=0;i<10;++i) stream_read<<<512,256>>>((float4*)d_nc, d_out, N/16);
    HIP_CHECK(hipDeviceSynchronize());
    gbw = (double)N*10/(now_sec()-gt0)/1e9;
    ct.join();
    printf("Simultaneous CPU+NonCoherent ZC: CPU=%.1f GB/s  GPU=%.1f GB/s  SUM=%.1f GB/s\n", cbw, gbw, cbw+gbw);

    HIP_CHECK(hipHostUnregister(p_norm)); free(p_norm);
    HIP_CHECK(hipHostFree(p_nc)); HIP_CHECK(hipFree(d_out));
}
