#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>
#include <immintrin.h>

#define HIP_CHECK(cmd) do { \
    hipError_t e = (cmd); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", e, hipGetErrorString(e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

__global__ void stream_read_kernel(const float4* __restrict__ src, float* __restrict__ out, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (size_t i = idx; i < n4; i += stride) {
        float4 v = src[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (idx < 256) out[idx] = acc.x + acc.y + acc.z + acc.w;
}

static double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static double cpu_stream_bw(const float* buf, size_t bytes, int n_threads, int iters) {
    size_t n_floats = bytes / sizeof(float);
    std::vector<std::thread> threads;
    std::vector<float> sink(n_threads, 0.f);
    double t0 = now_sec();
    for (int it = 0; it < iters; ++it) {
        threads.clear();
        for (int t = 0; t < n_threads; ++t) {
            size_t begin = (n_floats * t / n_threads) & ~15ULL;
            size_t end   = (n_floats * (t + 1) / n_threads) & ~15ULL;
            threads.emplace_back([&, t, begin, end]() {
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                const float* p = buf + begin;
                const float* pe = buf + end;
                for (; p + 64 <= pe; p += 64) {
                    a0 = _mm512_add_ps(a0, _mm512_loadu_ps(p));
                    a1 = _mm512_add_ps(a1, _mm512_loadu_ps(p + 16));
                    a2 = _mm512_add_ps(a2, _mm512_loadu_ps(p + 32));
                    a3 = _mm512_add_ps(a3, _mm512_loadu_ps(p + 48));
                }
                a0 = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
                sink[t] += _mm512_reduce_add_ps(a0);
            });
        }
        for (auto& th : threads) th.join();
    }
    double dt = now_sec() - t0;
    volatile float s = 0; for (float x : sink) s += x; (void)s;
    return (double)bytes * iters / dt / 1e9;
}

int main() {
    int devCount = 0;
    HIP_CHECK(hipGetDeviceCount(&devCount));
    printf("HIP devices: %d\n", devCount);
    int dev = 0, best_cus = 0;
    for (int i = 0; i < devCount; ++i) {
        hipDeviceProp_t prop;
        HIP_CHECK(hipGetDeviceProperties(&prop, i));
        printf("  [%d] %s  arch=%s  VRAM=%.2f GiB  CUs=%d  warpSize=%d  canMapHost=%d\n",
               i, prop.name, prop.gcnArchName, prop.totalGlobalMem / 1073741824.0,
               prop.multiProcessorCount, prop.warpSize, prop.canMapHostMemory);
        if (prop.multiProcessorCount > best_cus) { best_cus = prop.multiProcessorCount; dev = i; }
    }
    HIP_CHECK(hipSetDevice(dev));
    printf("Using device %d\n\n", dev);

    const size_t N_BYTES = 512ULL * 1024 * 1024; // 512 MiB
    const size_t N4 = N_BYTES / sizeof(float4);

    float4* d_buf = nullptr;
    float* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_buf, N_BYTES));
    HIP_CHECK(hipMalloc(&d_out, 256 * sizeof(float)));
    HIP_CHECK(hipMemset(d_buf, 1, N_BYTES));

    // 1. GPU VRAM read bandwidth
    stream_read_kernel<<<512, 256>>>(d_buf, d_out, N4);
    HIP_CHECK(hipDeviceSynchronize());
    double t0 = now_sec();
    int vram_iters = 50;
    for (int i = 0; i < vram_iters; ++i) {
        stream_read_kernel<<<512, 256>>>(d_buf, d_out, N4);
    }
    HIP_CHECK(hipDeviceSynchronize());
    double dt = now_sec() - t0;
    printf("1. GPU VRAM Read BW:            %.1f GB/s\n", (double)N_BYTES * vram_iters / dt / 1e9);

    // 2. Pinned host memory (hipHostMalloc)
    void* h_pinned = nullptr;
    HIP_CHECK(hipHostMalloc(&h_pinned, N_BYTES, hipHostMallocMapped));
    memset(h_pinned, 1, N_BYTES);

    // 2a. PCIe H2D DMA
    HIP_CHECK(hipMemcpy(d_buf, h_pinned, N_BYTES, hipMemcpyHostToDevice));
    HIP_CHECK(hipDeviceSynchronize());
    t0 = now_sec();
    int dma_iters = 10;
    for (int i = 0; i < dma_iters; ++i) {
        HIP_CHECK(hipMemcpyAsync(d_buf, h_pinned, N_BYTES, hipMemcpyHostToDevice, 0));
    }
    HIP_CHECK(hipDeviceSynchronize());
    dt = now_sec() - t0;
    printf("2a. PCIe H2D DMA BW (512 MiB):  %.1f GB/s\n", (double)N_BYTES * dma_iters / dt / 1e9);

    // 2b. Small chunk PCIe H2D DMA (2 MiB x 100 = 200 MiB, simulating per-expert transfer)
    t0 = now_sec();
    for (int i = 0; i < 100; ++i) {
        HIP_CHECK(hipMemcpyAsync(d_buf, (char*)h_pinned + (i % 64) * 2 * 1024 * 1024, 2 * 1024 * 1024, hipMemcpyHostToDevice, 0));
    }
    HIP_CHECK(hipDeviceSynchronize());
    dt = now_sec() - t0;
    printf("2b. PCIe H2D DMA BW (2 MiB):    %.1f GB/s\n", (double)(2 * 1024 * 1024) * 100 / dt / 1e9);

    // 3. GPU Zero-Copy direct read from pinned host memory over PCIe 5.0
    void* d_mapped = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(&d_mapped, h_pinned, 0));
    stream_read_kernel<<<512, 256>>>((const float4*)d_mapped, d_out, N4);
    HIP_CHECK(hipDeviceSynchronize());
    t0 = now_sec();
    int zc_iters = 10;
    for (int i = 0; i < zc_iters; ++i) {
        stream_read_kernel<<<512, 256>>>((const float4*)d_mapped, d_out, N4);
    }
    HIP_CHECK(hipDeviceSynchronize());
    dt = now_sec() - t0;
    printf("3. GPU Zero-Copy PCIe Read BW:  %.1f GB/s\n", (double)N_BYTES * zc_iters / dt / 1e9);

    // 4. CPU AVX-512 DDR5 Read BW
    for (int nt : {4, 8, 12, 16}) {
        double bw = cpu_stream_bw((const float*)h_pinned, N_BYTES, nt, 6);
        printf("4. CPU AVX-512 Read (%2d thr):   %.1f GB/s\n", nt, bw);
    }

    // 5. Simultaneous GPU Zero-Copy PCIe Read + CPU AVX-512 Read (different halves of 512 MiB)
    void* h_pinned2 = nullptr;
    HIP_CHECK(hipHostMalloc(&h_pinned2, N_BYTES, hipHostMallocMapped));
    memset(h_pinned2, 2, N_BYTES);
    void* d_mapped2 = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(&d_mapped2, h_pinned2, 0));

    t0 = now_sec();
    double gpu_bw = 0, cpu_bw = 0;
    std::thread cpu_th([&]() {
        cpu_bw = cpu_stream_bw((const float*)h_pinned, N_BYTES, 8, 6);
    });
    double gt0 = now_sec();
    for (int i = 0; i < 6; ++i) {
        stream_read_kernel<<<512, 256>>>((const float4*)d_mapped2, d_out, N4);
    }
    HIP_CHECK(hipDeviceSynchronize());
    gpu_bw = (double)N_BYTES * 6 / (now_sec() - gt0) / 1e9;
    cpu_th.join();
    printf("5. Simultaneous CPU(8t)+GPU_ZC: CPU=%.1f GB/s  GPU=%.1f GB/s  SUM=%.1f GB/s\n",
           cpu_bw, gpu_bw, cpu_bw + gpu_bw);

    // 6. Kernel launch latency (empty-ish kernel x 1000)
    t0 = now_sec();
    for (int i = 0; i < 1000; ++i) {
        stream_read_kernel<<<1, 32>>>(d_buf, d_out, 32);
    }
    HIP_CHECK(hipDeviceSynchronize());
    dt = now_sec() - t0;
    printf("6. HIP kernel launch latency:   %.2f us/launch\n", dt * 1e6 / 1000.0);

    HIP_CHECK(hipHostFree(h_pinned));
    HIP_CHECK(hipHostFree(h_pinned2));
    HIP_CHECK(hipFree(d_buf));
    HIP_CHECK(hipFree(d_out));
    return 0;
}
