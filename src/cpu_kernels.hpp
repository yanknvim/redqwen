#pragma once

#include "quant.hpp"
#include <cstdint>
#include <cstddef>
#include <atomic>
#include <thread>
#include <vector>
#include <functional>

namespace rq {

// Quantize float[k] (k multiple of 256) to block_q8_K[k/256]
void quantize_row_q8_k(const float* x, block_q8_K* y, int k);

// Fast AVX-512 VNNI dot products (k multiple of 256)
float vec_dot_q4_k_q8_k(int k, const block_q4_K* x, const block_q8_K* y);
float vec_dot_q5_k_q8_k(int k, const block_q5_K* x, const block_q8_K* y);
float vec_dot_q6_k_q8_k(int k, const block_q6_K* x, const block_q8_K* y);
float vec_dot_iq2_xxs_q8_k(int k, const block_iq2_xxs* x, const block_q8_K* y);
float vec_dot_iq2_xs_q8_k(int k, const block_iq2_xs* x, const block_q8_K* y);
float vec_dot_iq2_s_q8_k(int k, const block_iq2_s* x, const block_q8_K* y);
float vec_dot_iq3_xxs_q8_k(int k, const block_iq3_xxs* x, const block_q8_K* y);
float vec_dot_iq3_s_q8_k(int k, const block_iq3_s* x, const block_q8_K* y);
float vec_dot_iq1_s_q8_k(int k, const block_iq1_s* x, const block_q8_K* y);
float vec_dot_iq1_m_q8_k(int k, const block_iq1_m* x, const block_q8_K* y);
float vec_dot_iq4_xs_q8_k(int k, const block_iq4_xs* x, const block_q8_K* y);

// Reference FP32 dequantizers (for verification & embedding lookup)
void dequant_row_bf16(const uint16_t* x, float* y, int k);
void dequant_row_f16(const uint16_t* x, float* y, int k);
void dequant_row_iq4_nl(const block_iq4_nl* x, float* y, int k);
void dequant_row_q4_k(const block_q4_K* x, float* y, int k);
void dequant_row_q5_k(const block_q5_K* x, float* y, int k);
void dequant_row_q6_k(const block_q6_K* x, float* y, int k);
void dequant_row_q8_0(const block_q8_0* x, float* y, int k);

// Expert descriptor for CPU MoE execution
struct CpuExpertTask {
    const void* gate_ptr;
    const void* up_ptr;
    const void* down_ptr;
    GGMLType    gu_type;
    GGMLType    down_type;
    float       weight;
    int         tok_idx; // which token in batch [0..B-1]
};

// Persistent low-latency spin thread pool pinned to physical cores
class CpuPool {
public:
    explicit CpuPool(int n_threads = 8);
    ~CpuPool();

    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;

    int num_threads() const { return n_threads_; }

    // Execute fn(tid, n_threads) across all threads (including calling thread as tid=0)
    void parallel_for(const std::function<void(int, int)>& fn);

    // Run CPU-assigned MoE experts for a single token (n_embd=2048, n_ff=512).
    // x_in: float[n_embd], out: float[n_embd] (overwritten with weighted sum of tasks)
    void run_moe_single(
        const float* x_in,
        float* out,
        const CpuExpertTask* tasks,
        int n_tasks,
        int n_embd,
        int n_ff);

    // Run CPU-assigned MoE experts for a batch of tokens (B <= 512, groups by unique expert!)
    // x_in: float[B * n_embd], out: float[B * n_embd] (overwritten with weighted sum)
    void run_moe_batch(
        const float* x_in,
        float* out,
        int B,
        const CpuExpertTask* tasks,
        int n_tasks,
        int n_embd,
        int n_ff);

    // Set spinning mode (true during active decode/prefill for <1us wakeup; false when idle)
    void set_active(bool active) { active_spin_.store(active, std::memory_order_release); }

private:
    int n_threads_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> active_spin_{true};
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> done_count_{0};
    const std::function<void(int, int)>* current_fn_{nullptr};

    // Scratch buffers for single-token & batched MoE (zero heap allocations per layer!)
    std::vector<block_q8_K> x_q8k_;
    std::vector<float>      h_buf_;
    std::vector<block_q8_K> h_q8k_;
    struct BatchGroup {
        const void* gate_ptr;
        const void* up_ptr;
        const void* down_ptr;
        GGMLType    gu_type;
        GGMLType    down_type;
        int         start; // offset in flat pair arrays
        int         count; // number of tokens hitting this expert
    };
    std::vector<BatchGroup> grp_buf_;
    std::vector<int>        grp_toks_;
    std::vector<float>      grp_wts_;
    std::vector<int>        task_order_;
};

} // namespace rq
