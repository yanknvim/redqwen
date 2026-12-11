#pragma once

#include "gguf.hpp"
#include "cpu_kernels.hpp"
#include "hip_kernels.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace rq {

struct ModelConfig {
    int n_layers = 40;
    int n_layers_all = 41;
    int n_vocab = 248320;
    int n_embd = 2048;
    int hc = 4;
    int hc_lr = 256;
    int n_head = 16;
    int n_head_kv = 2;
    int head_dim = 256;
    int rope_dim = 64;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;

    int n_experts = 256;
    int n_expert_used = 8;
    int n_ff_exp = 512;
    int n_ff_shexp = 512;

    int ssm_conv_k = 4;
    int ssm_d_state = 128;
    int ssm_n_group = 16;
    int ssm_dt_rank = 32;
    int ssm_d_inner = 4096;

    std::array<bool, 48> is_recr{};
    std::array<int, 48>  compress_ratios{};

    int idx_n_head = 4;
    int idx_head_dim = 128;
    int idx_top_k = 2048;

    // PLE
    int ple_layer = -1;
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_n_heads = 16;
    int ple_head_dim = 128;
    int ple_conv_k = 4;
    int ple_eos_id = 248044;
    std::array<uint64_t, 8>  ple_multipliers{};
    std::array<uint32_t, 32> ple_head_offsets{};
    std::array<uint32_t, 32> ple_head_vocab_sizes{};
};

struct DeviceTensor {
    void*    ptr = nullptr;
    GGMLType type = GGMLType::F32;
    size_t   nbytes = 0;
};

struct LayerWeights {
    bool is_recr = false;
    bool has_ple = false;

    // HC
    DeviceTensor hc_attn_norm;
    DeviceTensor hc_attn_down_inject;
    DeviceTensor hc_attn_up;
    DeviceTensor hc_ffn_norm;
    DeviceTensor hc_ffn_down_inject;
    DeviceTensor hc_ffn_up;
    bool         hc_up_interleaved = false;

    // SSM (if is_recr)
    DeviceTensor attn_qkv_gate;
    DeviceTensor ssm_beta_alpha;
    DeviceTensor ssm_conv1d;
    DeviceTensor ssm_dt_bias;
    DeviceTensor ssm_a;
    DeviceTensor ssm_norm;
    DeviceTensor ssm_out;

    // Full Attention + Indexer (if !is_recr)
    DeviceTensor attn_q;
    DeviceTensor attn_k;
    DeviceTensor attn_v;
    DeviceTensor attn_output;
    DeviceTensor attn_q_norm;
    DeviceTensor attn_k_norm;
    DeviceTensor idx_q_proj;
    DeviceTensor idx_k_proj;
    DeviceTensor idx_q_norm;
    DeviceTensor idx_k_norm;

    // PLE (if has_ple)
    DeviceTensor ple_key;
    DeviceTensor ple_value;
    DeviceTensor ple_norm_key;
    DeviceTensor ple_norm_query;
    DeviceTensor ple_norm_conv;
    DeviceTensor ple_conv1d;

    // MoE Router + Shared Expert
    DeviceTensor ffn_gate_inp;
    DeviceTensor ffn_gate_inp_shexp;
    DeviceTensor ffn_gate_shexp;
    DeviceTensor ffn_up_shexp;
    DeviceTensor ffn_down_shexp;

    // MoE Experts metadata
    GGMLType gu_type = GGMLType::Q4_K;
    GGMLType down_type = GGMLType::Q5_K;
    size_t   exp_gu_bytes = 0;
    size_t   exp_down_bytes = 0;

    // Device array [256] of ExpertDesc (each points to VRAM or Zero-Copy pinned host RAM!)
    ExpertDesc* d_exps = nullptr;
    // Host mirror [256] of ExpertDesc (host pointers for CPU AVX-512 execution!)
    std::vector<ExpertDesc> h_exps;

    // NextN MTP extra tensors (only for blk.40)
    DeviceTensor nextn_eh_proj;
    DeviceTensor nextn_enorm;
    DeviceTensor nextn_hnorm;
    DeviceTensor nextn_hc_head_norm;
    DeviceTensor nextn_hc_head_down;
    DeviceTensor nextn_hc_head_up;
};

struct LayerState {
    // SSM state (if is_recr)
    float* ssm_state = nullptr;       // [32, 128, 128]
    float* conv_state = nullptr;      // [3, 8192]
    float* ssm_state_snap = nullptr;  // [4, 32, 128, 128] for MTP rollback
    float* conv_state_snap = nullptr; // [4, 3, 8192]

    // PLE conv history (if has_ple)
    float* ple_conv_hist = nullptr;      // [9, 8192]
    float* ple_conv_hist_snap = nullptr; // [4, 9, 8192]

    // Full Attention KV + Indexer cache (if !is_recr)
    void*       k_cache = nullptr;    // [max_ctx, 2, ...] (Q8_0 / TQ4 / TQ3)
    void*       v_cache = nullptr;    // [max_ctx, 2, ...] (Q8_0 / TQ4 / TQ3)
    float*      idx_k_raw = nullptr;  // [1024, 128] ring buffer
    float*      idx_k_pool = nullptr; // [max_ctx/4, 128]
};

struct EngineOptions {
    std::string model_path;
    std::string mtp_path;
    int   max_ctx = 131072;
    int   cpu_threads = 8;
    int   vram_margin_mib = 1024;
    float cpu_ram_share = 0.60f;  // Fraction of RAM-resident MoE experts run on CPU vs GPU Zero-Copy
    bool  enable_hybrid_cpu = true;
    bool  enable_mtp = true;
    int   draft_max = 3;
    float spec_min_p = 0.5f;      // Strata-style MTP confidence threshold (0 = always draft full draft_max)
    bool  enable_prompt_lookup = true; // Strata-style zero-cost prompt-lookup drafting
    KvCacheType kv_cache_type = KvCacheType::Q8_0; // KV cache format: q8_0, tq4, tq3
    std::string hot_experts_file; // Optional pre-calibrated expert frequency table
};

class RedQwenEngine {
public:
    RedQwenEngine() = default;
    ~RedQwenEngine();

    bool init(const EngineOptions& opts);
    void shutdown();

    void reset_state();

    // Forward pass for a batch of tokens (B = 1..512).
    // Writes logits for the LAST token (or all tokens if need_all_logits) into out_logits (if non-null).
    // Returns argmax token of the last position (or fills out_argmax[0..B-1]).
    void forward(
        const int32_t* tokens,
        int B,
        bool compute_logits,      // compute output.weight projection?
        bool all_logits,          // compute logits for all B tokens or only last token?
        bool save_mtp_snapshots,  // save per-token SSM/conv/PLE snapshots (for B <= 4 MTP verify)
        float* h_logits_out,      // optional host buffer [n_out * n_vocab]
        int32_t* h_argmax_out,    // optional host buffer [n_out]
        float* d_h_nextn_out = nullptr, // optional device buffer [B * 8192] capturing trunk hidden state
        TopKItem* h_topk_out = nullptr, // optional host buffer [n_out * TOPK_K] (GPU top-64!)
        const PenaltySpec* penalties = nullptr); // optional GPU-side logit penalties

    // Rollback state after MTP verification: keep `n_accept` out of `B_verified` tokens (1 <= n_accept <= B_verified).
    // Restores SSM/conv/PLE states from snapshot[n_accept - 1] and rewinds pos_ to pos_before + n_accept.
    void rollback_to_snapshot(int snap_idx, int new_pos);

    // MTP speculative decoding: run 1 draft step on blk.40 given (token_id, d_h_in [8192], pos_mtp)
    // Produces next draft token argmax (and optionally copies draft logits [n_vocab], top-1 prob, or GPU top-64) and updates d_h_out [8192].
    int32_t mtp_draft_step(int32_t token_id, const float* d_h_in, float* d_h_out, int pos_mtp,
                           float* h_logits_out = nullptr, float* out_max_prob = nullptr,
                           TopKItem* h_topk_out = nullptr, const PenaltySpec* penalties = nullptr);

    // Sync MTP KV cache by running blk.40 on accepted tokens' (tok_embd, h_trunk) pairs (chunks of <= 8)
    void mtp_feed_accepted(const int32_t* next_tokens, const float* d_h_trunk, int pos_start, int count,
                           float* d_h_last_out, int32_t* next_draft_tok_out);

    // Convenience for prefill MTP sync: feed (next_tokens[0..count-1], d_res_hc_[0..count-1]) in chunks of 8
    void mtp_feed_from_res_hc(const int32_t* next_tokens, int pos_start, int count);

    // Copy d_res_hc_[idx] (or last token if idx < 0) into device buffer d_dst [8192]
    void copy_res_hc(float* d_dst, int idx = -1, bool sync = false);
    float* d_mtp_res() const { return d_mtp_res_; }

    int pos() const { return pos_; }
    int max_ctx() const { return max_ctx_; }
    bool has_mtp() const { return has_mtp_; }
    int draft_max() const { return opts_.draft_max; }
    float spec_min_p() const { return opts_.spec_min_p; }
    bool enable_prompt_lookup() const { return opts_.enable_prompt_lookup; }
    const ModelConfig& cfg() const { return cfg_; }
    const GGUFFile& gguf() const { return gguf_; }
    const std::vector<int32_t>& token_history() const { return token_history_; }
    float vram_expert_ratio() const { return vram_expert_ratio_; }

    // Hot-expert promotion / statistics / tuning
    void set_cpu_ram_share(float s) { opts_.cpu_ram_share = s; }
    float cpu_ram_share() const { return opts_.cpu_ram_share; }
    void profile_single_token(int32_t tok, int B = 1);
    void reset_expert_stats();
    void decay_expert_stats(float factor = 0.85f);
    double get_vram_hit_rate() const;
    int promote_hot_experts(int max_swaps = 2048); // swap hottest RAM experts with coldest VRAM experts!
    bool save_expert_stats(const std::string& path) const;

private:
    void parse_config();
    void load_dense_weights();
    void load_mtp_weights(const GGUFFile& src_gguf);
    void allocate_states_and_scratch();
    void load_and_place_moe_experts();
    void start_cpu_worker();
    void stop_cpu_worker();

    void compute_token_embd_host(const int32_t* tokens, int B, float* h_out);
    void prefetch_ple_rows_host(const int32_t* tokens, int B, int pos_start, std::vector<uint32_t>& out_rows);
    void gather_ple_embd_host(const std::vector<uint32_t>& rows, int B, float* h_out);
    void compute_ple_embd_host(const int32_t* tokens, int B, int pos_start, float* h_out);

    void run_hc_mix(const LayerWeights& lw, bool is_ffn, const float* res_hc,
                    float* mixed_out, float* inject_out, int B, bool xn_pre_normed = false);
    void run_layer_ssm(int il, const float* x_in, float* out, int B, bool save_snap);
    void run_layer_qsa(int il, const LayerWeights& lw, LayerState& ls,
                       const float* x_in, float* out, int pos_start,
                       const DynamicStepParams* d_dyn, int pool_bucket_max, int B);
    void run_layer_moe(int il, const LayerWeights& lw, const float* x_in,
                       float* res_hc, const float* inject, int B, bool allow_hybrid_cpu,
                       const DynamicStepParams* d_dyn, const float* next_norm_w = nullptr);
    void emit_trunk_and_head(int B, int pos_start, bool compute_logits, bool all_logits,
                             bool save_snap, const DynamicStepParams* d_dyn, int pool_bucket_max,
                             bool want_topk = false);
    void apply_penalties_device(const PenaltySpec* penalties);
    void destroy_graphs();

    EngineOptions opts_;
    ModelConfig   cfg_;
    GGUFFile      gguf_;
    GGUFFile      mtp_gguf_;
    bool          has_mtp_ = false;
    int           max_ctx_ = 0;
    int           pos_ = 0;
    int           last_forward_B_ = 0;
    float         vram_expert_ratio_ = 0.0f;

    // Token history for PLE n-gram hashing
    std::vector<int32_t> token_history_;

    // Host mmap pointers for token_embd and PLE table (supports BF16, IQ4_NL, Q8_0, F16, F32)
    const void* h_tok_embd_ = nullptr;
    GGMLType    tok_embd_type_ = GGMLType::IQ4_NL;
    const void* h_ple_embd_ = nullptr;
    GGMLType    ple_embd_type_ = GGMLType::IQ4_NL;
    bool        all_experts_in_vram_ = false;

    // GPU handles
    hipStream_t    stream_ = nullptr;
    rocblas_handle rocblas_ = nullptr;

    // Global weights on GPU
    DeviceTensor d_hc_head_norm_;
    DeviceTensor d_hc_head_down_;
    DeviceTensor d_hc_head_up_;
    bool         hc_head_q6k_ = false;
    bool         mtp_hc_head_q6k_ = false;
    DeviceTensor d_output_;

    std::vector<LayerWeights> layers_;     // 40 trunk layers
    LayerWeights              mtp_layer_;  // blk.40
    std::vector<LayerState>   states_;     // 40 trunk states
    LayerState                mtp_state_;  // blk.40 KV + indexer cache

    // Big contiguous VRAM & pinned RAM pools for MoE experts
    void*  d_moe_vram_pool_ = nullptr;
    size_t d_moe_vram_bytes_ = 0;
    void*  h_moe_pinned_pool_ = nullptr;
    void*  d_moe_zc_pool_ = nullptr; // device-mapped pointer to h_moe_pinned_pool_
    size_t h_moe_pinned_bytes_ = 0;
    void*  mtp_exp_vram_bufs_[3] = {nullptr, nullptr, nullptr};

    // Expert hit statistics (mapped pinned host memory so GPU updates and CPU reads cleanly!)
    uint32_t* h_exp_hits_ = nullptr;
    uint32_t* d_exp_hits_ = nullptr;

    // Scratch buffers on GPU
    int    max_batch_ = 512;
    float* d_embd_in_ = nullptr;     // [max_batch, 2048]
    float* d_ple_embd_ = nullptr;    // [max_batch, 2048]
    float* d_res_hc_ = nullptr;      // [max_batch, 8192]
    float* d_xn_ = nullptr;          // [max_batch, 8192]
    float* d_hc_lo_inj_ = nullptr;   // [max_batch, 260]
    float* d_hc_lo_ = nullptr;       // [max_batch, 256]
    float* d_hc_inj_ = nullptr;      // [max_batch, 4]
    float* d_hc_gate_ = nullptr;     // [max_batch, 8192]
    float* d_mixed_ = nullptr;       // [max_batch, 2048]
    float* d_block_out_ = nullptr;   // [max_batch, 2048]
    float* d_qkvz_ = nullptr;        // [max_batch, 12288]
    float* d_ba_ = nullptr;          // [max_batch, 64]
    float* d_ssm_q_ = nullptr;       // [max_batch, 2048]
    float* d_ssm_k_ = nullptr;       // [max_batch, 2048]
    float* d_ssm_v_ = nullptr;       // [max_batch, 4096]
    float* d_ssm_g_ = nullptr;       // [max_batch, 32]
    float* d_ssm_beta_ = nullptr;    // [max_batch, 32]
    float* d_ssm_normed_ = nullptr;  // [max_batch, 4096]
    float* d_qsa_qfull_ = nullptr;   // [max_batch, 8192]
    float* d_qsa_k_ = nullptr;       // [max_batch, 512]
    float* d_qsa_v_ = nullptr;       // [max_batch, 512]
    float* d_qsa_q_ = nullptr;       // [max_batch, 4096]
    float* d_qsa_gate_ = nullptr;    // [max_batch, 4096]
    float* d_qsa_out_ = nullptr;     // [max_batch, 4096]
    float* d_qsa_partial_ = nullptr; // [max_batch, 16, 16, 258]
    float* d_idx_k_ = nullptr;       // [max_batch, 128]
    float* d_idx_q_raw_ = nullptr;   // [max_batch, 512]
    float* d_idx_q_ = nullptr;       // [max_batch, 512]
    float* d_idx_scores_ = nullptr;  // [max_batch, max_ctx/4]
    int32_t* d_idx_topk_ = nullptr;  // [max_batch, 512]
    float* d_ple_key_ = nullptr;     // [max_batch, 8192]
    float* d_ple_val_ = nullptr;     // [max_batch, 2048]
    float* d_router_logits_ = nullptr; // [max_batch, 256]
    float* d_moe_h_ = nullptr;       // [64, 512]
    float* d_moe_out_ = nullptr;     // [max_batch, 2048]
    float* d_shexp_g_ = nullptr;     // [max_batch, 512]
    float* d_shexp_u_ = nullptr;     // [max_batch, 512]
    float* d_shexp_h_ = nullptr;     // [max_batch, 512]
    float* d_shexp_out_ = nullptr;   // [max_batch, 2048]
    float* d_shexp_gate_ = nullptr;  // [max_batch]
    float* d_logits_ = nullptr;      // [8, 248320]
    int32_t* d_argmax_ = nullptr;    // [8]
    float*   d_argmax_prob_ = nullptr; // [8]
    TopKItem* d_topk_ = nullptr;     // [8, TOPK_K]
    PenaltyEntry* d_penalty_entries_ = nullptr;
    size_t   penalty_cap_ = 0;
    float* d_mtp_eh_ = nullptr;      // [8 * 4, 4096]
    float* d_mtp_res_ = nullptr;     // [8, 8192]
    float* d_mtp_h_in_ = nullptr;    // [8192] fixed input slot for HIP-graphed mtp_draft_step!
    void*  d_gemm_scratch_ = nullptr;
    size_t d_gemm_scratch_bytes_ = 0;

    // Pinned host staging buffers for embd & PLE upload
    float* h_embd_stage_ = nullptr;
    float* h_mtp_feed_embd_ = nullptr;
    float* h_ple_stage_ = nullptr;
    int32_t* h_argmax_stage_ = nullptr;
    float*   h_argmax_prob_stage_ = nullptr;
    TopKItem* h_topk_stage_ = nullptr;
    PenaltyEntry* h_penalty_stage_ = nullptr;
    uint8_t* h_swap_stage_ = nullptr;
    size_t   h_swap_stage_bytes_ = 0;

    // Hybrid GPU<->CPU MoE dispatch structures
    GpuMoeList*        d_gpu_moe_list_ = nullptr;
    HybridMailbox*     h_mailbox_ = nullptr;
    HybridMailbox*     d_mailbox_ = nullptr;
    DynamicStepParams* h_dyn_ = nullptr;
    DynamicStepParams* d_dyn_ = nullptr;
    DynamicStepParams* h_dyn_feed_ = nullptr;
    DynamicStepParams* d_dyn_feed_ = nullptr;
    RollbackEntry*     d_rollback_table_ = nullptr;
    int                n_rollback_entries_ = 0;
    uint32_t           mailbox_step_ = 0;

    // HIP Graph cache for B=1 decode and B=4 MTP verification
    struct CachedGraph {
        int B = 0;
        bool save_snap = false;
        bool all_logits = false;
        int pool_bucket = -1;
        bool want_topk = false;
        hipGraphExec_t exec = nullptr;
    };
    std::vector<CachedGraph> graph_cache_;
    struct CachedMtpGraph {
        int pool_bucket = -1;
        bool with_prob = false;
        bool want_topk = false;
        hipGraphExec_t exec = nullptr;
    };
    std::vector<CachedMtpGraph> mtp_graph_cache_;
    struct CachedMtpFeedGraph {
        int count = 0;
        hipGraphExec_t exec = nullptr;
    };
    std::vector<CachedMtpFeedGraph> mtp_feed_graph_cache_;
    bool enable_hip_graphs_ = true;

    // Dedicated CPU hybrid MoE worker
    std::unique_ptr<CpuPool> cpu_pool_;
    std::thread              cpu_coord_thread_;
    std::atomic<bool>        cpu_coord_stop_{false};

    // Prefill MoE pinned host & device staging buffers (for B > 8, zero-sync GPU VRAM+ZC + CPU AVX-512!)
    float* h_prefill_router_ = nullptr;   // [max_batch * 256]
    float* h_prefill_x_ = nullptr;        // [max_batch * 2048]
    float* h_prefill_moe_out_ = nullptr;  // [max_batch * 2048]
    PrefillExpertGroup* d_pf_groups_ = nullptr; // [256]
    int32_t*            d_pf_tids_ = nullptr;   // [max_batch * 8]
    float*              d_pf_wts_ = nullptr;    // [max_batch * 8]
    float*              d_pf_h_ = nullptr;      // [max_batch * 8 * 512]
    float*              d_pf_cpu_out_ = nullptr;// [max_batch * 2048]
};

} // namespace rq
