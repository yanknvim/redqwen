#pragma once

#include "quant.hpp"
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdint>
#include <cstddef>

namespace rq {

#define HIP_CHECK(cmd) do { \
    hipError_t _e = (cmd); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", _e, hipGetErrorString(_e), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

#define ROCBLAS_CHECK(cmd) do { \
    rocblas_status _s = (cmd); \
    if (_s != rocblas_status_success) { \
        fprintf(stderr, "rocBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

// Per-expert device descriptor stored in VRAM array [n_layers * n_experts]
struct ExpertDesc {
    const void* gate_ptr;   // VRAM or Zero-Copy pinned host ptr
    const void* up_ptr;
    const void* down_ptr;
    uint32_t    gu_type;    // GGMLType
    uint32_t    down_type;  // GGMLType
    uint32_t    is_vram;    // 1 if in VRAM, 0 if in pinned host RAM
    uint32_t    pad;
};

// Coherent GPU<->CPU mailbox for zero-sync hybrid MoE co-execution
struct alignas(64) HybridMailbox {
    volatile uint32_t gpu_ready;   // GPU increments to step_id when x + cpu_tasks are ready
    volatile uint32_t cpu_done;    // CPU sets to step_id when cpu_out is written
    volatile uint32_t skip_step;   // GPU writes step_id if n_cpu_tasks == 0 (skips waking CPU!)
    volatile int32_t  layer_idx;
    volatile int32_t  batch_size;  // B (usually 1 or <= 8)
    volatile int32_t  n_cpu_tasks; // number of (tok, expert) pairs for CPU
    volatile int32_t  shutdown;
    int32_t  cpu_exp_ids[64];      // up to 8 tokens * 8 experts
    int32_t  cpu_tok_ids[64];
    float    cpu_weights[64];
    float    x_in[8 * 2048];       // input activations for CPU
    float    cpu_out[8 * 2048];    // CPU MoE partial output
};

// GPU MoE dispatch list written by router kernel (stays purely in VRAM!)
// Deduplicates active experts across tokens B=1..8 so each expert weight is read ONLY ONCE!
struct GpuMoeList {
    int32_t n_unique;
    uint32_t skip_step;         // VRAM copy of skip_step (avoids PCIe atomics when n_cpu_tasks == 0!)
    int32_t unique_exp[64];
    uint32_t tok_mask[64];      // bit t set if token t uses unique_exp[u]
    float   tok_wt[64][8];      // routing weight for token t on unique_exp[u]
};

// Dynamic per-step parameters in mapped host memory (allows capturing full 40-layer HIP Graph!)
struct alignas(64) DynamicStepParams {
    int32_t  pos_start;
    uint32_t step_base;
    float    cpu_ram_share;
    int32_t  pad;
};

// Pre-allocate internal kernel scratch buffers before HIP Graph capture
void hip_prealloc_scratch();

// ============================================================================
// Linear / GEMV / Prefill GEMM interface
// ============================================================================
// y[B, M] = x[B, K] @ W[M, K]^T
// Automatically uses wave32 quantized GEMV for B <= 8, or dequant+rocBLAS FP16/FP32 GEMM for B > 8!
void hip_linear(
    rocblas_handle rb,
    hipStream_t stream,
    const void* W,
    GGMLType w_type,
    const float* x,
    float* y,
    int M,
    int K,
    int B,
    void* scratch_fp16,     // reusable device scratch >= max(M*K, B*K)*2 bytes for prefill
    size_t scratch_bytes);

struct LinearGroupItem {
    const void* W;
    GGMLType    w_type;
    float*      y;
    int         M;
};

// Grouped dense GEMV sharing input x[B, K]: single Q8_1 quant + single grid launch (B <= 8),
// automatically falls back to per-matrix hip_linear for prefill (B > 8).
void hip_linear_grouped(
    rocblas_handle rb,
    hipStream_t stream,
    const float* x,
    int K,
    int B,
    const LinearGroupItem* items,
    int n_items,
    void* scratch_fp16,
    size_t scratch_bytes);

// Decode GEMV (B <= 8) reusing the already-populated global block_q8_1 buffer (zero k_quant_q8_1 launch!).
void hip_linear_prequant(
    hipStream_t stream,
    const void* W,
    GGMLType w_type,
    float* y,
    int M,
    int K,
    int B);

// ============================================================================
// Hyper-Connection (HC) kernels
// ============================================================================
// Grouped RMSNorm over [n_embd=2048, hc=4, B] with gamma[8192] -> xn[8192, B]
void hip_hc_norm(hipStream_t stream, const float* res_hc, const float* gamma, float* xn,
                 int n_embd, int hc, int B, float eps);

// Split lo_inject[B, hc_lr + hc] -> lo[B, hc_lr] = silu(x / hc), inject[B, hc] = x / hc
void hip_hc_scale_silu_split(hipStream_t stream, const float* lo_inject, float* lo, float* inject,
                             int hc_lr, int hc, int B);

// Fused scale(1/hc) + silu for head_mix (no inject)
void hip_scale_silu(hipStream_t stream, float* x, int n, float scale);

// Fused HC pre-gated collapse: mixed[b, d] = (1/hc) * sum_c xn[b, c*n_embd+d] * sigmoid(gate[b, c*n_embd+d])
void hip_hc_pre_gated(hipStream_t stream, const float* xn, const float* gate, float* mixed,
                      int n_embd, int hc, int B, bool gate_interleaved = false);

// Fused HC down_inject (Q8_0 [260 x 8192]) + scale(1/4) + SiLU + split -> lo[B, 256], inject[B, 4]!
void hip_hc_down_inject_fused(hipStream_t stream, const void* w_di_q8, const float* xn,
                              float* lo, float* inject, int hc_lr, int hc, int hc_dim, int B);

// Fused HC up projection (Q8_0 [8192 x 256]) + sigmoid gate * xn + mean over hc streams -> mixed[B, 2048]!
void hip_hc_up_pre_gated(hipStream_t stream, const void* w_up_q8, const float* lo,
                         const float* xn, float* mixed, int n_embd, int hc, int hc_lr, int B);

// High-occupancy fused HC mix pipeline (Q8_0 or Q6_K, supports interleaved w_up [n_embd, hc, hc_lr] and pre-normed xn_q!):
// If xn_pre_normed == false, runs fused k_hc_norm_q8_1 first; else reuses d_xn and g_q8_1_buf from hip_hc_combine_and_norm!
void hip_hc_mix_fast(hipStream_t stream,
                     const float* res_hc, const float* w_norm,
                     const void* w_di, GGMLType di_type,
                     const void* w_up, GGMLType up_type, bool w_up_interleaved,
                     float* d_xn, float* d_lo, float* mixed_out, float* inject_out,
                     int n_embd, int hc, int hc_lr, int B, float eps,
                     bool xn_pre_normed = false);

// Fused HC combine: res_hc[b, c*n_embd+d] += (2*sigmoid(inject[b, c])) * block_out[b, d]
// If wait_mailbox != nullptr, waits for wait_mailbox->cpu_done >= step_id (or dyn->step_base + layer_off) and adds cpu_out!
// If next_norm_w != nullptr (and B <= 8), fuses the NEXT layer/block's hc_norm + Q8_1 quantization into the SAME kernel!
void hip_hc_combine(hipStream_t stream, float* res_hc, const float* block_out, const float* extra_add,
                    const float* inject, HybridMailbox* wait_mailbox, uint32_t wait_step,
                    const DynamicStepParams* d_dyn, uint32_t layer_off,
                    int n_embd, int hc, int B,
                    const float* next_norm_w = nullptr, float* d_xn_out = nullptr, float eps = 1e-6f,
                    const uint32_t* gpu_skip_step = nullptr);

// Replicate embedding[B, n_embd] -> res_hc[B, hc * n_embd]
void hip_hc_init(hipStream_t stream, const float* embd, float* res_hc, int n_embd, int hc, int B);

// ============================================================================
// PLE (Per-Layer Token Embedding) kernel (blk.1)
// ============================================================================
void hip_ple_apply(
    hipStream_t stream,
    float* res_hc,               // [B, 8192] in/out
    const float* ple_key,        // [B, 8192]
    const float* ple_value,      // [B, 2048]
    const float* norm_key,       // [8192] F32
    const float* norm_query,     // [8192] F32
    const float* norm_conv,      // [8192] F32
    const void* conv_w,          // [8192, 4] F16 / BF16 / F32 (ggml [4, 8192])
    GGMLType conv_w_type,
    float* conv_hist,            // [9, 8192] F32 ring/history state (in/out)
    float* conv_hist_snap,       // optional [B, 9, 8192] snapshot for MTP rollback (nullptr if unused)
    int n_embd, int hc, int B, float eps);

// ============================================================================
// SSM / Gated DeltaNet kernels (31 recurrent layers)
// ============================================================================
// Computes conv1d (k=4) + conv state update + SiLU + L2 norm on Q/K, and beta/gate from ba[B, 64]
void hip_ssm_prep(
    hipStream_t stream,
    const float* qkvz,           // [B, 12288] (first 8192 = qkv, last 4096 = z)
    const float* ba,             // [B, 64] (first 32 = beta_raw, last 32 = alpha_raw)
    const float* conv_w,         // [8192, 4] F32 (ggml [4, 8192])
    const float* dt_bias,        // [32] F32
    const float* ssm_a,          // [32] F32
    float* conv_state,           // [3, 8192] F32 (in/out)
    float* conv_state_snap,      // optional [B, 3, 8192] snapshot for MTP rollback
    float* q_out,                // [B, 16, 128]
    float* k_out,                // [B, 16, 128]
    float* v_out,                // [B, 32, 128]
    float* g_out,                // [B, 32]
    float* beta_out,             // [B, 32]
    int B, float eps);

// Gated DeltaNet recurrent step + fused gated RMSNorm (rms_norm(out, ssm_norm) * sigmoid(z))
// State layout: [32, 128, 128] (head, col, row) matching ggml transposed layout!
void hip_gdn_and_norm(
    hipStream_t stream,
    const float* q,              // [B, 16, 128]
    const float* k,              // [B, 16, 128]
    const float* v,              // [B, 32, 128]
    const float* g,              // [B, 32]
    const float* beta,           // [B, 32]
    const float* qkvz,           // [B, 12288] (z is at offset +8192 per token)
    const float* ssm_norm_w,     // [128] F32
    float* ssm_state,            // [32, 128, 128] F32 (in/out)
    float* ssm_state_snap,       // optional [B, 32, 128, 128] snapshot for MTP rollback
    float* out_normed,           // [B, 4096] F32
    int B, float eps,
    bool quant_q8_out = false);

// ============================================================================
// QSA Full Attention + Indexer kernels (10 layers + blk.40 MTP)
// ============================================================================
// Split Qcur_full -> Q + gate, RMSNorm Q/K, IMRoPE (64 dims, theta=1e7), store K/V in KV cache (Q8_0 / TQ4 / TQ3)
void hip_qsa_qkv_prep(
    hipStream_t stream,
    const float* qcur_full,      // [B, 8192] (16 heads * 2 * 256 interleaved [Q|gate])
    const float* k_in,           // [B, 512]  (2 heads * 256)
    const float* v_in,           // [B, 512]  (2 heads * 256)
    const float* q_norm_w,       // [256] F32
    const float* k_norm_w,       // [256] F32
    float* q_out,                // [B, 16, 256]
    float* gate_out,             // [B, 16, 256]
    void* k_cache,               // [max_ctx, 2, ...] (block_q8_0[8] / block_tq4_k / block_tq3_k)
    void* v_cache,               // [max_ctx, 2, ...] (block_q8_0[8] / block_tq4_v / block_tq3_v)
    KvCacheType kv_type,
    int pos_start,
    const DynamicStepParams* d_dyn,
    int B,
    float eps,
    float rope_theta);

// Store raw indexer_k [B, 128], update completed 4-token pooled keys (mean -> RMSNorm -> IMRoPE),
// and prepare indexer_q [B, 4, 128] (RMSNorm -> IMRoPE)
void hip_qsa_indexer_prep(
    hipStream_t stream,
    const float* idx_k_raw_in,   // [B, 128]
    const float* idx_q_in,       // [B, 512] (4 heads * 128)
    const float* idx_k_norm_w,   // [128] F32
    const float* idx_q_norm_w,   // [128] F32
    float* idx_k_raw_cache,      // [1024, 128] F32 ring buffer
    float* idx_k_pool_cache,     // [max_ctx/4, 128] F32
    float* idx_q_out,            // [B, 4, 128] F32
    int pos_start,
    const DynamicStepParams* d_dyn,
    int B,
    float eps,
    float rope_theta);

// Score all visible pools for each query token and select top-512 pool indices (when seq_len > 2048)
void hip_qsa_indexer_topk(
    hipStream_t stream,
    const float* idx_q,          // [B, 4, 128]
    const float* idx_k_pool,     // [max_ctx/4, 128]
    float* scores_scratch,       // [B, max_pools] F32
    int32_t* topk_pools_out,     // [B, 512] int32 (pool indices)
    int pos_start,
    const DynamicStepParams* d_dyn,
    int pool_bucket_max,         // >= max visible pools when using graph capture (0 = auto from pos_start)
    int B);

// Flash-Decoding GQA over Q8_0 / TQ4 / TQ3 KV cache (dense when pos < 2048, sparse over top-512 pools + tail when pos >= 2048)
// Fuses `* sigmoid(gate)` on the output (and inverse WHT rotation for TurboQuant)!
void hip_qsa_flash_attn(
    hipStream_t stream,
    const float* q,              // [B, 16, 256]
    const float* gate,           // [B, 16, 256]
    const void* k_cache,         // [max_ctx, 2, ...]
    const void* v_cache,         // [max_ctx, 2, ...]
    KvCacheType kv_type,
    const int32_t* topk_pools,   // [B, 512] (used when pos >= 2048)
    float* out,                  // [B, 4096]
    float* partial_scratch,      // [B, 16, 32, 258]
    int pos_start,
    const DynamicStepParams* d_dyn,
    int B,
    float kq_scale,
    bool quant_q8_out = false);

// ============================================================================
// Hybrid MoE Router + GPU MoE (VRAM + Zero-Copy PCIe) + Shared Expert
// ============================================================================
// Computes router softmax + top-8 + norm, zeroes moe_out, partitions experts into GPU list & CPU mailbox,
// triggers CPU mailbox (if enabled and cpu_tasks > 0)!
void hip_moe_route_and_dispatch(
    hipStream_t stream,
    const float* router_logits,  // [B, 256]
    const float* x_in,           // [B, 2048]
    const ExpertDesc* layer_exps,// [256]
    GpuMoeList* gpu_list,
    float* moe_out_to_zero,      // [B, n_embd] zeroed inside this kernel (eliminates hipMemsetAsync!)
    HybridMailbox* mailbox,      // nullptr to run 100% on GPU (VRAM + Zero-Copy)
    uint32_t step_id,
    const DynamicStepParams* d_dyn,
    uint32_t layer_off,
    int layer_idx,
    int B,
    int n_embd,
    float cpu_ram_share,
    uint32_t* expert_hits);

// Execute all experts in gpu_list (VRAM or Zero-Copy PCIe) -> moe_out[B, n_embd] (overwrites!)
void hip_moe_gpu_exec(
    hipStream_t stream,
    const float* x_in,           // [B, n_embd]
    const ExpertDesc* layer_exps,// [256]
    const GpuMoeList* gpu_list,
    float* h_scratch,            // [512, n_ff]
    float* moe_out,              // [B, n_embd]
    int B,
    int n_embd,
    int n_ff,
    bool x_already_q8 = false);

// Batched zero-sync Prefill VRAM MoE: executes ALL active VRAM experts of a layer in 2 kernel launches!
struct PrefillExpertGroup {
    int32_t exp_id;
    int32_t start;  // offset into flat tok_ids / weights arrays
    int32_t count;  // number of tokens hitting this expert
    int32_t pad;
};
void hip_moe_prefill_vram(
    hipStream_t stream,
    const float* x_in,                    // [B, n_embd]
    const ExpertDesc* layer_exps,         // [256]
    const PrefillExpertGroup* d_groups,   // [n_groups]
    const int32_t* d_tok_ids,             // [total_pairs]
    const float* d_weights,               // [total_pairs]
    int n_groups,
    int total_pairs,
    float* h_scratch,                     // [total_pairs, n_ff]
    float* moe_out,                       // [B, n_embd] (zeroed if zero_out, then accumulated!)
    int B, int n_embd, int n_ff,
    bool zero_out = true);

// Single-read FP16 Tensor-Core (rocBLAS) prefill for heavy experts (count > 8)
void hip_moe_prefill_gemm_expert(
    rocblas_handle rb,
    hipStream_t stream,
    const float* x_in,                    // [B, n_embd]
    const ExpertDesc& h_exp_dev_ptrs,     // device pointers (VRAM or Zero-Copy PCIe) for this expert
    const int32_t* d_tok_ids_slice,       // [count]
    const float* d_weights_slice,         // [count]
    int count,
    float* moe_out,                       // [B, n_embd] (accumulated!)
    void* scratch_buf, size_t scratch_bytes,
    int n_embd, int n_ff);

// Shared expert FFN (Q8_0) + sigmoid gate -> shexp_out[B, n_embd]
void hip_shexp_silu_mul(hipStream_t stream, const float* gate, const float* up, float* h, int n);
void hip_shexp_gate_apply(hipStream_t stream, float* shexp_out, const float* gate_scalar, int n_embd, int B);
// Fused 2-launch Shared Expert for B <= 8 (supports Q8_0 and Q4_K!)
void hip_shexp_fused(
    hipStream_t stream,
    const float* x_in,
    const void* w_gate, GGMLType gate_type,
    const void* w_up,   GGMLType up_type,
    const void* w_down, GGMLType down_type,
    const float* w_gate_inp_f32,
    float* h_buf, float* gate_scalar_buf, float* shexp_out,
    int n_embd, int n_ff, int B);

// ============================================================================
// MTP (blk.40) helpers
// ============================================================================
// Compute enorm(tok_embd) [B, n_embd] and hnorm(h) [B, 4, n_embd], concat -> [B, 4, 2*n_embd]
void hip_mtp_prep_eh(
    hipStream_t stream,
    const float* tok_embd,       // [B, 2048]
    const float* h_state,        // [B, 8192]
    const float* enorm_w,        // [2048]
    const float* hnorm_w,        // [8192]
    float* eh_concat,            // [B * 4, 4096]
    int n_embd, int hc, int B, float eps);

// Argmax on GPU (optional out_max_prob computes exact softmax probability of argmax token!)
void hip_argmax(hipStream_t stream, const float* logits, int32_t* out_idx, int vocab_size, int B,
                float* out_max_prob = nullptr);

// GPU-side penalty + Top-K 64 extraction (reduces D2H from B*248k floats to B*64 pairs!)
static constexpr int TOPK_K = 64;

struct TopKItem {
    int32_t id;
    float   val;
};

struct PenaltyEntry {
    int32_t row;
    int32_t tok;
    int32_t count;
    int32_t pad;
};

struct PenaltySpec {
    const PenaltyEntry* entries = nullptr;
    int   n_entries = 0;
    float repeat_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
};

void hip_apply_penalties(hipStream_t stream, float* logits, int vocab_size,
                         const PenaltyEntry* d_entries, int n_entries,
                         float repeat_penalty, float frequency_penalty, float presence_penalty);

// Extracts exact top-64 (id, logit) per row in descending order (ties broken by smaller id).
// Optionally also writes out_argmax[b] = out_topk[b * 64].id.
void hip_topk64(hipStream_t stream, const float* logits, TopKItem* out_topk, int32_t* out_argmax,
                int vocab_size, int B);

// Single-launch vectorized snapshot rollback (replaces 61 separate hipMemcpyAsync D2D calls!)
struct RollbackEntry {
    float*       dst;
    const float* snap_base;
    uint32_t     n_floats;
    uint32_t     pad;
};
void hip_rollback_snapshots(hipStream_t stream, const RollbackEntry* d_entries, int n_entries, int snap_idx);

} // namespace rq
