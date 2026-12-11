#include <hip/hip_runtime.h>
#include <cstdio>
#include <atomic>
#include <chrono>
#include <thread>

#define HIP_CHECK(cmd) do { hipError_t e = (cmd); if (e != hipSuccess) { fprintf(stderr, "HIP err %d (%s) at %d\n", e, hipGetErrorString(e), __LINE__); exit(1); } } while(0)
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Mailbox {
    volatile uint32_t gpu_ready;
    volatile uint32_t cpu_done;
    float x[2048];
    float out[2048];
};

__global__ void k_signal_and_wait(Mailbox* mb, uint32_t step) {
    if (threadIdx.x == 0) {
        mb->x[0] = (float)step;
        __threadfence_system();
        mb->gpu_ready = step;
        __threadfence_system();
        // spin wait for cpu
        while (mb->cpu_done < step) {
            __threadfence_system();
        }
        mb->x[1] = mb->out[0];
    }
}

__global__ void k_write_only(float* dst, uint32_t step) {
    if (threadIdx.x == 0) dst[0] = (float)step;
}

int main() {
    HIP_CHECK(hipSetDevice(0));
    hipStream_t st;
    HIP_CHECK(hipStreamCreate(&st));

    // Test 1: hipStreamSynchronize round-trip (40 layers)
    float* h_x; HIP_CHECK(hipHostMalloc(&h_x, 8192, hipHostMallocMapped));
    float* d_x; HIP_CHECK(hipHostGetDevicePointer((void**)&d_x, h_x, 0));
    k_write_only<<<1, 32, 0, st>>>(d_x, 1);
    HIP_CHECK(hipStreamSynchronize(st));
    double t0 = now_us();
    for (int i = 1; i <= 400; ++i) {
        k_write_only<<<1, 32, 0, st>>>(d_x, i);
        HIP_CHECK(hipStreamSynchronize(st));
    }
    printf("1. hipStreamSynchronize round-trip: %.2f us/step (40 layers = %.2f ms)\n",
           (now_us()-t0)/400.0, (now_us()-t0)/400.0 * 40 / 1000.0);

    // Test 2: Fine-grained coherent Mailbox GPU<->CPU spin (400 steps in 1 stream without hipStreamSync!)
    Mailbox* h_mb = nullptr;
    HIP_CHECK(hipHostMalloc(&h_mb, sizeof(Mailbox), hipHostMallocMapped | hipHostMallocCoherent));
    h_mb->gpu_ready = 0;
    h_mb->cpu_done = 0;
    Mailbox* d_mb = nullptr;
    HIP_CHECK(hipHostGetDevicePointer((void**)&d_mb, h_mb, 0));

    std::thread cpu([&]() {
        for (uint32_t s = 1; s <= 400; ++s) {
            while (__atomic_load_n(&h_mb->gpu_ready, __ATOMIC_ACQUIRE) < s) {
                __builtin_ia32_pause();
            }
            h_mb->out[0] = h_mb->x[0] + 1.0f;
            __atomic_store_n(&h_mb->cpu_done, s, __ATOMIC_RELEASE);
        }
    });

    t0 = now_us();
    for (uint32_t s = 1; s <= 400; ++s) {
        k_signal_and_wait<<<1, 32, 0, st>>>(d_mb, s);
    }
    HIP_CHECK(hipStreamSynchronize(st));
    double dt = now_us() - t0;
    cpu.join();
    printf("2. Coherent GPU<->CPU mailbox RTT:  %.2f us/step (40 layers = %.2f ms), check=%.1f\n",
           dt/400.0, dt/400.0 * 40 / 1000.0, h_mb->x[1]);

    HIP_CHECK(hipHostFree(h_mb));
    HIP_CHECK(hipHostFree(h_x));
    HIP_CHECK(hipStreamDestroy(st));
    return 0;
}
