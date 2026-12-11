#include "model.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <pthread.h>
#include <sched.h>

namespace rq {

static void pin_to_core0() {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(0, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
}

static DeviceTensor upload_tensor(const GGUFTensor& t) {
    DeviceTensor dt;
    dt.type   = t.type;
    dt.nbytes = t.nbytes;
    HIP_CHECK(hipMalloc(&dt.ptr, dt.nbytes));
    HIP_CHECK(hipMemcpy(dt.ptr, t.data, dt.nbytes, hipMemcpyHostToDevice));
    return dt;
}

static DeviceTensor upload_dense_linear(const GGUFTensor& t) {
    if (t.type == GGMLType::Q4_K && (t.nbytes % sizeof(block_q4_K) == 0)) {
        size_t nb = t.nbytes / sizeof(block_q4_K);
        std::vector<block_q4_K_rpk> rbuf(nb);
        repack_q4_K(reinterpret_cast<const block_q4_K*>(t.data), rbuf.data(), nb);
        DeviceTensor dt;
        dt.type   = GGMLType::Q4_K_RPK;
        dt.nbytes = nb * sizeof(block_q4_K_rpk);
        HIP_CHECK(hipMalloc(&dt.ptr, dt.nbytes));
        HIP_CHECK(hipMemcpy(dt.ptr, rbuf.data(), dt.nbytes, hipMemcpyHostToDevice));
        return dt;
    }
    if (t.type == GGMLType::Q5_K && (t.nbytes % sizeof(block_q5_K) == 0)) {
        size_t nb = t.nbytes / sizeof(block_q5_K);
        std::vector<block_q5_K_rpk> rbuf(nb);
        repack_q5_K(reinterpret_cast<const block_q5_K*>(t.data), rbuf.data(), nb);
        DeviceTensor dt;
        dt.type   = GGMLType::Q5_K_RPK;
        dt.nbytes = nb * sizeof(block_q5_K_rpk);
        HIP_CHECK(hipMalloc(&dt.ptr, dt.nbytes));
        HIP_CHECK(hipMemcpy(dt.ptr, rbuf.data(), dt.nbytes, hipMemcpyHostToDevice));
        return dt;
    }
    return upload_tensor(t);
}

static DeviceTensor upload_tensor_as_q8_0(const GGUFTensor& t) {
    if (t.type == GGMLType::F32 && !t.dims.empty() && (t.dims[0] % QK8_0 == 0)) {
        size_t n_elems = t.nbytes / sizeof(float);
        size_t nb = n_elems / QK8_0;
        std::vector<block_q8_0> qbuf(nb);
        quantize_f32_to_q8_0(reinterpret_cast<const float*>(t.data), qbuf.data(), n_elems);
        DeviceTensor dt;
        dt.type   = GGMLType::Q8_0;
        dt.nbytes = nb * sizeof(block_q8_0);
        HIP_CHECK(hipMalloc(&dt.ptr, dt.nbytes));
        HIP_CHECK(hipMemcpy(dt.ptr, qbuf.data(), dt.nbytes, hipMemcpyHostToDevice));
        return dt;
    }
    return upload_tensor(t);
}

static DeviceTensor upload_hc_tensor_q6k(const GGUFTensor& t, bool interleave_hc, int n_embd, int hc) {
    if (t.type == GGMLType::Q8_0 && t.dims.size() >= 2 && (t.dims[0] % QK_K == 0)) {
        const size_t K = (size_t)t.dims[0];
        const size_t M = (size_t)t.dims[1];
        const size_t nb_k = (M * K) / QK_K;
        const size_t n_k_per_row = K / QK_K;
        std::vector<block_q6_K> qbuf(nb_k);
        const block_q8_0* src = reinterpret_cast<const block_q8_0*>(t.data);
        quantize_q8_0_to_q6_K(src, qbuf.data(), M * K);
        if (interleave_hc && (int)M == hc * n_embd && n_k_per_row == 1) {
            std::vector<block_q6_K> ibuf(nb_k);
            for (int d = 0; d < n_embd; ++d) {
                for (int c = 0; c < hc; ++c) {
                    ibuf[(size_t)d * hc + c] = qbuf[(size_t)c * n_embd + d];
                }
            }
            qbuf.swap(ibuf);
        }
        DeviceTensor dt;
        dt.type   = GGMLType::Q6_K;
        dt.nbytes = nb_k * sizeof(block_q6_K);
        HIP_CHECK(hipMalloc(&dt.ptr, dt.nbytes));
        HIP_CHECK(hipMemcpy(dt.ptr, qbuf.data(), dt.nbytes, hipMemcpyHostToDevice));
        return dt;
    }
    return upload_tensor(t);
}

// Convert HC head down/up tensors (BF16, Q4_K, or Q8_0) to Q6_K for 1-launch k_hc_down_up_1launch_q6k!
// For down [256 x 8192]: pads 4 zero inject rows -> [260 x 8192].
// For up   [8192 x 256]: interleaves to [n_embd=2048, hc=4, 1 block_q6_K].
static DeviceTensor upload_hc_head_q6k(const GGUFTensor& t, bool pad_inject_rows, bool interleave_hc, int n_embd, int hc) {
    if (t.dims.size() >= 2 && (t.dims[0] % QK_K == 0) &&
        (t.type == GGMLType::BF16 || t.type == GGMLType::Q4_K || t.type == GGMLType::Q8_0)) {
        const size_t K = (size_t)t.dims[0];
        const size_t M = (size_t)t.dims[1];
        const size_t n_k_per_row = K / QK_K;
        const size_t nb_k = M * n_k_per_row;
        std::vector<block_q6_K> qbuf(nb_k);
        if (t.type == GGMLType::BF16) {
            quantize_bf16_to_q6_K(reinterpret_cast<const uint16_t*>(t.data), qbuf.data(), M * K);
        } else if (t.type == GGMLType::Q4_K) {
            quantize_q4_K_to_q6_K(reinterpret_cast<const block_q4_K*>(t.data), qbuf.data(), nb_k);
        } else {
            quantize_q8_0_to_q6_K(reinterpret_cast<const block_q8_0*>(t.data), qbuf.data(), M * K);
        }
        if (pad_inject_rows) {
            size_t extra = (size_t)hc * n_k_per_row;
            qbuf.resize(nb_k + extra);
            std::memset(qbuf.data() + nb_k, 0, extra * sizeof(block_q6_K));
        }
        if (interleave_hc && (int)M == hc * n_embd && n_k_per_row == 1) {
            std::vector<block_q6_K> ibuf(nb_k);
            for (int d = 0; d < n_embd; ++d) {
                for (int c = 0; c < hc; ++c) {
                    ibuf[(size_t)d * hc + c] = qbuf[(size_t)c * n_embd + d];
                }
            }
            qbuf.swap(ibuf);
        }
        DeviceTensor dt;
        dt.type   = GGMLType::Q6_K;
        dt.nbytes = qbuf.size() * sizeof(block_q6_K);
        HIP_CHECK(hipMalloc(&dt.ptr, dt.nbytes));
        HIP_CHECK(hipMemcpy(dt.ptr, qbuf.data(), dt.nbytes, hipMemcpyHostToDevice));
        return dt;
    }
    return upload_tensor(t);
}

static void free_dt(DeviceTensor& dt) {
    if (dt.ptr) {
        (void)hipFree(dt.ptr);
        dt.ptr = nullptr;
    }
}

void RedQwenEngine::destroy_graphs() {
    for (auto& g : graph_cache_) {
        if (g.exec) (void)hipGraphExecDestroy(g.exec);
    }
    graph_cache_.clear();
    for (auto& g : mtp_graph_cache_) {
        if (g.exec) (void)hipGraphExecDestroy(g.exec);
    }
    mtp_graph_cache_.clear();
    for (auto& g : mtp_feed_graph_cache_) {
        if (g.exec) (void)hipGraphExecDestroy(g.exec);
    }
    mtp_feed_graph_cache_.clear();
}

RedQwenEngine::~RedQwenEngine() {
    shutdown();
}

void RedQwenEngine::shutdown() {
    stop_cpu_worker();
    destroy_graphs();

    free_dt(d_hc_head_norm_);
    free_dt(d_hc_head_down_);
    free_dt(d_hc_head_up_);
    free_dt(d_output_);

    auto free_layer = [](LayerWeights& lw) {
        free_dt(lw.hc_attn_norm); free_dt(lw.hc_attn_down_inject); free_dt(lw.hc_attn_up);
        free_dt(lw.hc_ffn_norm);  free_dt(lw.hc_ffn_down_inject);  free_dt(lw.hc_ffn_up);
        free_dt(lw.attn_qkv_gate); free_dt(lw.ssm_beta_alpha); free_dt(lw.ssm_conv1d);
        free_dt(lw.ssm_dt_bias); free_dt(lw.ssm_a); free_dt(lw.ssm_norm); free_dt(lw.ssm_out);
        free_dt(lw.attn_q); free_dt(lw.attn_k); free_dt(lw.attn_v); free_dt(lw.attn_output);
        free_dt(lw.attn_q_norm); free_dt(lw.attn_k_norm);
        free_dt(lw.idx_q_proj); free_dt(lw.idx_k_proj); free_dt(lw.idx_q_norm); free_dt(lw.idx_k_norm);
        free_dt(lw.ple_key); free_dt(lw.ple_value); free_dt(lw.ple_norm_key);
        free_dt(lw.ple_norm_query); free_dt(lw.ple_norm_conv); free_dt(lw.ple_conv1d);
        free_dt(lw.ffn_gate_inp); free_dt(lw.ffn_gate_inp_shexp);
        free_dt(lw.ffn_gate_shexp); free_dt(lw.ffn_up_shexp); free_dt(lw.ffn_down_shexp);
        free_dt(lw.nextn_eh_proj); free_dt(lw.nextn_enorm); free_dt(lw.nextn_hnorm);
        free_dt(lw.nextn_hc_head_norm); free_dt(lw.nextn_hc_head_down); free_dt(lw.nextn_hc_head_up);
        if (lw.d_exps) { hipFree(lw.d_exps); lw.d_exps = nullptr; }
    };
    for (auto& lw : layers_) free_layer(lw);
    free_layer(mtp_layer_);
    layers_.clear();

    auto free_state = [](LayerState& ls) {
        if (ls.ssm_state) { hipFree(ls.ssm_state); ls.ssm_state = nullptr; }
        if (ls.conv_state) { hipFree(ls.conv_state); ls.conv_state = nullptr; }
        if (ls.ssm_state_snap) { hipFree(ls.ssm_state_snap); ls.ssm_state_snap = nullptr; }
        if (ls.conv_state_snap) { hipFree(ls.conv_state_snap); ls.conv_state_snap = nullptr; }
        if (ls.ple_conv_hist) { hipFree(ls.ple_conv_hist); ls.ple_conv_hist = nullptr; }
        if (ls.ple_conv_hist_snap) { hipFree(ls.ple_conv_hist_snap); ls.ple_conv_hist_snap = nullptr; }
        if (ls.k_cache) { hipFree(ls.k_cache); ls.k_cache = nullptr; }
        if (ls.v_cache) { hipFree(ls.v_cache); ls.v_cache = nullptr; }
        if (ls.idx_k_raw) { hipFree(ls.idx_k_raw); ls.idx_k_raw = nullptr; }
        if (ls.idx_k_pool) { hipFree(ls.idx_k_pool); ls.idx_k_pool = nullptr; }
    };
    for (auto& ls : states_) free_state(ls);
    free_state(mtp_state_);
    states_.clear();

    if (d_moe_vram_pool_) { hipFree(d_moe_vram_pool_); d_moe_vram_pool_ = nullptr; }
    if (h_moe_pinned_pool_) {
        hipHostUnregister(h_moe_pinned_pool_);
        free(h_moe_pinned_pool_);
        h_moe_pinned_pool_ = nullptr;
        d_moe_zc_pool_ = nullptr;
    }
    if (h_exp_hits_) { hipHostFree(h_exp_hits_); h_exp_hits_ = nullptr; d_exp_hits_ = nullptr; }

    auto hf = [](auto*& p) { if (p) { hipFree(p); p = nullptr; } };
    hf(d_embd_in_); hf(d_ple_embd_); hf(d_res_hc_); hf(d_xn_);
    hf(d_hc_lo_inj_); hf(d_hc_lo_); hf(d_hc_inj_); hf(d_hc_gate_);
    hf(d_mixed_); hf(d_block_out_); hf(d_qkvz_); hf(d_ba_);
    hf(d_ssm_q_); hf(d_ssm_k_); hf(d_ssm_v_); hf(d_ssm_g_); hf(d_ssm_beta_); hf(d_ssm_normed_);
    hf(d_qsa_qfull_); hf(d_qsa_k_); hf(d_qsa_v_); hf(d_qsa_q_); hf(d_qsa_gate_);
    hf(d_qsa_out_); hf(d_qsa_partial_); hf(d_idx_k_); hf(d_idx_q_raw_); hf(d_idx_q_);
    hf(d_idx_scores_); hf(d_idx_topk_); hf(d_ple_key_); hf(d_ple_val_);
    hf(d_router_logits_); hf(d_moe_h_); hf(d_moe_out_);
    hf(d_shexp_g_); hf(d_shexp_u_); hf(d_shexp_h_); hf(d_shexp_out_); hf(d_shexp_gate_);
    hf(d_logits_); hf(d_argmax_); hf(d_argmax_prob_); hf(d_topk_); hf(d_penalty_entries_);
    penalty_cap_ = 0;
    hf(d_mtp_eh_); hf(d_mtp_res_); hf(d_mtp_h_in_);
    hf(d_gemm_scratch_); hf(d_gpu_moe_list_); hf(d_rollback_table_); n_rollback_entries_ = 0;
    hf(d_pf_groups_); hf(d_pf_tids_); hf(d_pf_wts_); hf(d_pf_h_); hf(d_pf_cpu_out_);

    if (h_embd_stage_)        { (void)hipHostFree(h_embd_stage_);        h_embd_stage_ = nullptr; }
    if (h_mtp_feed_embd_)     { (void)hipHostFree(h_mtp_feed_embd_);     h_mtp_feed_embd_ = nullptr; }
    if (h_ple_stage_)         { (void)hipHostFree(h_ple_stage_);         h_ple_stage_ = nullptr; }
    if (h_argmax_stage_)      { (void)hipHostFree(h_argmax_stage_);      h_argmax_stage_ = nullptr; }
    if (h_argmax_prob_stage_) { (void)hipHostFree(h_argmax_prob_stage_); h_argmax_prob_stage_ = nullptr; }
    if (h_topk_stage_)        { (void)hipHostFree(h_topk_stage_);        h_topk_stage_ = nullptr; }
    if (h_penalty_stage_)     { (void)hipHostFree(h_penalty_stage_);     h_penalty_stage_ = nullptr; }
    if (h_swap_stage_)        { (void)hipHostFree(h_swap_stage_);        h_swap_stage_ = nullptr; h_swap_stage_bytes_ = 0; }
    if (h_prefill_router_)  { (void)hipHostFree(h_prefill_router_);  h_prefill_router_ = nullptr; }
    if (h_prefill_x_)       { (void)hipHostFree(h_prefill_x_);       h_prefill_x_ = nullptr; }
    if (h_prefill_moe_out_) { (void)hipHostFree(h_prefill_moe_out_); h_prefill_moe_out_ = nullptr; }
    if (h_mailbox_)         { (void)hipHostFree(h_mailbox_);         h_mailbox_ = nullptr; d_mailbox_ = nullptr; }
    if (h_dyn_)             { (void)hipHostFree(h_dyn_);             h_dyn_ = nullptr;     d_dyn_ = nullptr; }
    if (h_dyn_feed_)        { (void)hipHostFree(h_dyn_feed_);        h_dyn_feed_ = nullptr; d_dyn_feed_ = nullptr; }
    for (int i = 0; i < 3; ++i) hf(mtp_exp_vram_bufs_[i]);

    if (rocblas_) { rocblas_destroy_handle(rocblas_); rocblas_ = nullptr; }
    if (stream_)  { hipStreamDestroy(stream_); stream_ = nullptr; }
    cpu_pool_.reset();
    gguf_.close();
    mtp_gguf_.close();
}

bool RedQwenEngine::init(const EngineOptions& opts) {
    shutdown();
    opts_ = opts;
    max_ctx_ = opts.max_ctx;

    // 1. Select discrete RX 9070 XT GPU (highest CU count)
    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));
    int best_dev = 0, best_cus = -1;
    for (int i = 0; i < dev_count; ++i) {
        hipDeviceProp_t prop;
        HIP_CHECK(hipGetDeviceProperties(&prop, i));
        if (prop.multiProcessorCount > best_cus) {
            best_cus = prop.multiProcessorCount;
            best_dev = i;
        }
    }
    HIP_CHECK(hipSetDevice(best_dev));
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, best_dev));
    fprintf(stderr, "[redqwen] GPU[%d]: %s (%s, %.2f GiB VRAM, %d CUs, wave%d)\n",
            best_dev, prop.name, prop.gcnArchName,
            prop.totalGlobalMem / 1073741824.0, prop.multiProcessorCount, prop.warpSize);

    HIP_CHECK(hipStreamCreate(&stream_));
    ROCBLAS_CHECK(rocblas_create_handle(&rocblas_));

    // 2. Load GGUF
    fprintf(stderr, "[redqwen] Loading GGUF: %s\n", opts.model_path.c_str());
    if (!gguf_.load(opts.model_path)) return false;
    parse_config();

    bool mtp_in_main_gguf = false;
    if (opts.enable_mtp) {
        bool want_self = (opts.mtp_path.empty() || opts.mtp_path == "self");
        bool want_auto = (opts.mtp_path == "auto");
        if ((want_self || want_auto) && gguf_.find_tensor("blk.40.nextn.eh_proj.weight") != nullptr) {
            has_mtp_ = true;
            mtp_in_main_gguf = true;
            fprintf(stderr, "[redqwen] Using in-file MTP draft layer (blk.40, %s experts!)\n",
                    ggml_type_name(gguf_.require_tensor("blk.40.ffn_gate_exps.weight").type));
        } else if (!want_self) {
            std::string mpath = want_auto ? "/home/yank/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf" : opts.mtp_path;
            if (mtp_gguf_.load(mpath)) {
                has_mtp_ = true;
                fprintf(stderr, "[redqwen] Loaded MTP draft model: %s (%zu tensors)\n",
                        mpath.c_str(), mtp_gguf_.tensors().size());
            } else {
                fprintf(stderr, "[redqwen] Warning: could not load MTP %s, continuing without MTP\n",
                        mpath.c_str());
            }
        }
    }

    // 3. Load dense weights, MTP weights, allocate KV/SSM states & scratch FIRST so we know exact free VRAM for MoE!
    load_dense_weights();
    if (has_mtp_) load_mtp_weights(mtp_in_main_gguf ? gguf_ : mtp_gguf_);
    allocate_states_and_scratch();
    load_and_place_moe_experts();

    // 4. Initialize CPU thread pool & background hybrid MoE worker
    cpu_pool_ = std::make_unique<CpuPool>(opts_.cpu_threads);
    if (opts_.enable_hybrid_cpu && !all_experts_in_vram_) {
        start_cpu_worker();
    }

    reset_state();

    size_t free_b = 0, tot_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &tot_b));
    fprintf(stderr, "[redqwen] Ready! ctx=%d, MTP=%s, hybrid_cpu=%s (share=%.2f), VRAM used=%.2f/%.2f GiB (free=%.2f GiB)\n",
            max_ctx_, has_mtp_ ? "ON" : "OFF",
            opts_.enable_hybrid_cpu ? "ON" : "OFF", opts_.cpu_ram_share,
            (tot_b - free_b) / 1073741824.0, tot_b / 1073741824.0, free_b / 1073741824.0);
    return true;
}

void RedQwenEngine::parse_config() {
    cfg_.n_layers_all   = (int)gguf_.get_u64("qwen4exp.block_count", 41);
    int nextn           = (int)gguf_.get_u64("qwen4exp.nextn_predict_layers", 1);
    cfg_.n_layers       = cfg_.n_layers_all - nextn;
    cfg_.n_embd         = (int)gguf_.get_u64("qwen4exp.embedding_length", 2048);
    cfg_.n_head         = (int)gguf_.get_u64("qwen4exp.attention.head_count", 16);
    cfg_.n_head_kv      = (int)gguf_.get_u64("qwen4exp.attention.head_count_kv", 2);
    cfg_.head_dim       = (int)gguf_.get_u64("qwen4exp.attention.key_length", 256);
    cfg_.rope_dim       = (int)gguf_.get_u64("qwen4exp.rope.dimension_count", 64);
    cfg_.rope_theta     = (float)gguf_.get_f64("qwen4exp.rope.freq_base", 10000000.0);
    cfg_.rms_eps        = (float)gguf_.get_f64("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    cfg_.hc             = (int)gguf_.get_u64("qwen4exp.hyper_connection.count", 4);
    cfg_.hc_lr          = (int)gguf_.get_u64("qwen4exp.hyper_connection.low_rank", 256);
    cfg_.n_experts      = (int)gguf_.get_u64("qwen4exp.expert_count", 256);
    cfg_.n_expert_used  = (int)gguf_.get_u64("qwen4exp.expert_used_count", 8);
    cfg_.n_ff_exp       = (int)gguf_.get_u64("qwen4exp.expert_feed_forward_length", 512);
    cfg_.n_ff_shexp     = (int)gguf_.get_u64("qwen4exp.expert_shared_feed_forward_length", 512);
    cfg_.ssm_conv_k     = (int)gguf_.get_u64("qwen4exp.ssm.conv_kernel", 4);
    cfg_.ssm_d_state    = (int)gguf_.get_u64("qwen4exp.ssm.state_size", 128);
    cfg_.ssm_n_group    = (int)gguf_.get_u64("qwen4exp.ssm.group_count", 16);
    cfg_.ssm_dt_rank    = (int)gguf_.get_u64("qwen4exp.ssm.time_step_rank", 32);
    cfg_.ssm_d_inner    = (int)gguf_.get_u64("qwen4exp.ssm.inner_size", 4096);
    cfg_.idx_n_head     = (int)gguf_.get_u64("qwen4exp.attention.indexer.head_count", 4);
    cfg_.idx_head_dim   = (int)gguf_.get_u64("qwen4exp.attention.indexer.key_length", 128);
    cfg_.idx_top_k      = (int)gguf_.get_u64("qwen4exp.attention.indexer.top_k", 2048);

    const auto& out_t = gguf_.require_tensor("output.weight");
    cfg_.n_vocab = (int)out_t.dims[1];

    if (const auto* rv = gguf_.get_kv("qwen4exp.attention.recurrent_layers")) {
        for (size_t i = 0; i < rv->arr_bool.size() && i < 48; ++i) cfg_.is_recr[i] = rv->arr_bool[i];
    }
    if (const auto* cv = gguf_.get_kv("qwen4exp.attention.compress_ratios")) {
        for (size_t i = 0; i < cv->arr_u64.size() && i < 48; ++i) cfg_.compress_ratios[i] = (int)cv->arr_u64[i];
        for (size_t i = 0; i < cv->arr_i64.size() && i < 48; ++i) cfg_.compress_ratios[i] = (int)cv->arr_i64[i];
    }

    if (const auto* pl = gguf_.get_kv("qwen4exp.ple.layers")) {
        if (!pl->arr_u64.empty()) cfg_.ple_layer = (int)pl->arr_u64[0];
        else if (!pl->arr_i64.empty()) cfg_.ple_layer = (int)pl->arr_i64[0];
        cfg_.ple_ngram_size      = (int)gguf_.get_u64("qwen4exp.ple.ngram_size", 3);
        cfg_.ple_heads_per_ngram = (int)gguf_.get_u64("qwen4exp.ple.heads_per_ngram", 8);
        cfg_.ple_n_heads         = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
        cfg_.ple_head_dim        = (int)gguf_.get_u64("qwen4exp.embedding_length_per_layer_input", 128);
        cfg_.ple_conv_k          = (int)gguf_.get_u64("qwen4exp.ple.conv_kernel", 4);
        cfg_.ple_eos_id          = (int)gguf_.get_u64("qwen4exp.ple.eos_token_id", 248044);
        if (const auto* m = gguf_.get_kv("qwen4exp.ple.layer_multipliers")) {
            for (size_t i = 0; i < m->arr_u64.size() && i < 8; ++i) cfg_.ple_multipliers[i] = m->arr_u64[i];
        }
        if (const auto* o = gguf_.get_kv("qwen4exp.ple.head_offsets")) {
            for (size_t i = 0; i < o->arr_u64.size() && i < 32; ++i) cfg_.ple_head_offsets[i] = (uint32_t)o->arr_u64[i];
        }
        if (const auto* vs = gguf_.get_kv("qwen4exp.ple.head_vocab_sizes")) {
            for (size_t i = 0; i < vs->arr_u64.size() && i < 32; ++i) cfg_.ple_head_vocab_sizes[i] = (uint32_t)vs->arr_u64[i];
        }
    }
}

void RedQwenEngine::load_dense_weights() {
    // Host-resident embeddings (zero VRAM cost! Supports BF16, IQ4_NL, Q8_0, F16, F32)
    const auto& te = gguf_.require_tensor("token_embd.weight");
    h_tok_embd_    = te.data;
    tok_embd_type_ = te.type;
    if (cfg_.ple_layer >= 0) {
        const auto& pe = gguf_.require_tensor("per_layer_token_embd.weight");
        h_ple_embd_    = pe.data;
        ple_embd_type_ = pe.type;
    }

    // Global GPU head weights (convert HC head down/up to Q6_K padded+interleaved for 1-launch head!)
    d_hc_head_norm_ = upload_tensor(gguf_.require_tensor("output_hc_norm.weight"));
    d_hc_head_down_ = upload_hc_head_q6k(gguf_.require_tensor("output_hc_down.weight"), true, false, cfg_.n_embd, cfg_.hc);
    d_hc_head_up_   = upload_hc_head_q6k(gguf_.require_tensor("output_hc_up.weight"), false, true, cfg_.n_embd, cfg_.hc);
    hc_head_q6k_    = (d_hc_head_down_.type == GGMLType::Q6_K && d_hc_head_up_.type == GGMLType::Q6_K);
    d_output_       = upload_dense_linear(gguf_.require_tensor("output.weight"));

    layers_.resize(cfg_.n_layers);
    size_t dense_bytes = d_hc_head_norm_.nbytes + d_hc_head_down_.nbytes + d_hc_head_up_.nbytes + d_output_.nbytes;

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto& lw = layers_[il];
        lw.is_recr = cfg_.is_recr[il];
        lw.has_ple = (il == cfg_.ple_layer);
        std::string p = "blk." + std::to_string(il) + ".";

        auto up = [&](const std::string& suf) -> DeviceTensor {
            auto dt = upload_tensor(gguf_.require_tensor(p + suf));
            dense_bytes += dt.nbytes;
            return dt;
        };
        auto up_lin = [&](const std::string& suf) -> DeviceTensor {
            auto dt = upload_dense_linear(gguf_.require_tensor(p + suf));
            dense_bytes += dt.nbytes;
            return dt;
        };

        lw.hc_attn_norm        = up("hc_attn_norm.weight");
        lw.hc_attn_down_inject = upload_hc_tensor_q6k(gguf_.require_tensor(p + "hc_attn_down_inject.weight"), false, cfg_.n_embd, cfg_.hc);
        dense_bytes           += lw.hc_attn_down_inject.nbytes;
        lw.hc_attn_up          = upload_hc_tensor_q6k(gguf_.require_tensor(p + "hc_attn_up.weight"), true, cfg_.n_embd, cfg_.hc);
        dense_bytes           += lw.hc_attn_up.nbytes;
        lw.hc_ffn_norm         = up("hc_ffn_norm.weight");
        lw.hc_ffn_down_inject  = upload_hc_tensor_q6k(gguf_.require_tensor(p + "hc_ffn_down_inject.weight"), false, cfg_.n_embd, cfg_.hc);
        dense_bytes           += lw.hc_ffn_down_inject.nbytes;
        lw.hc_ffn_up           = upload_hc_tensor_q6k(gguf_.require_tensor(p + "hc_ffn_up.weight"), true, cfg_.n_embd, cfg_.hc);
        dense_bytes           += lw.hc_ffn_up.nbytes;
        lw.hc_up_interleaved   = (lw.hc_attn_up.type == GGMLType::Q6_K && lw.hc_ffn_up.type == GGMLType::Q6_K);

        if (lw.is_recr) {
            lw.attn_qkv_gate  = up_lin("attn_qkv_gate.weight");
            lw.ssm_beta_alpha = up("ssm_beta_alpha.weight");
            lw.ssm_conv1d     = up("ssm_conv1d.weight");
            lw.ssm_dt_bias    = up("ssm_dt.bias");
            lw.ssm_a          = up("ssm_a");
            lw.ssm_norm       = up("ssm_norm.weight");
            lw.ssm_out        = up_lin("ssm_out.weight");
        } else {
            lw.attn_q      = up_lin("attn_q.weight");
            lw.attn_k      = up("attn_k.weight");
            lw.attn_v      = up("attn_v.weight");
            lw.attn_output = up_lin("attn_output.weight");
            lw.attn_q_norm = up("attn_q_norm.weight");
            lw.attn_k_norm = up("attn_k_norm.weight");
            lw.idx_q_proj  = up("indexer.q_proj.weight");
            lw.idx_k_proj  = up("indexer.k_proj.weight");
            lw.idx_q_norm  = up("indexer.q_norm.weight");
            lw.idx_k_norm  = up("indexer.k_norm.weight");
        }

        if (lw.has_ple) {
            lw.ple_key        = up("ple_key.weight");
            lw.ple_value      = up("ple_value.weight");
            lw.ple_norm_key   = up("ple_norm_key.weight");
            lw.ple_norm_query = up("ple_norm_query.weight");
            lw.ple_norm_conv  = up("ple_norm_conv.weight");
            lw.ple_conv1d     = up("ple_conv1d.weight");
        }

        lw.ffn_gate_inp       = upload_tensor_as_q8_0(gguf_.require_tensor(p + "ffn_gate_inp.weight"));
        dense_bytes          += lw.ffn_gate_inp.nbytes;
        lw.ffn_gate_inp_shexp = up("ffn_gate_inp_shexp.weight");
        lw.ffn_gate_shexp     = up("ffn_gate_shexp.weight");
        lw.ffn_up_shexp       = up("ffn_up_shexp.weight");
        lw.ffn_down_shexp     = up("ffn_down_shexp.weight");
    }
    fprintf(stderr, "[redqwen] Uploaded dense weights to VRAM: %.2f GiB\n", dense_bytes / 1073741824.0);
}

void RedQwenEngine::load_mtp_weights(const GGUFFile& src_gguf) {
    auto& lw = mtp_layer_;
    lw.is_recr = false;
    lw.has_ple = false;
    std::string p = "blk.40.";
    size_t mtp_bytes = 0;

    auto up = [&](const std::string& suf) -> DeviceTensor {
        auto dt = upload_tensor(src_gguf.require_tensor(p + suf));
        mtp_bytes += dt.nbytes;
        return dt;
    };
    auto up_lin = [&](const std::string& suf) -> DeviceTensor {
        auto dt = upload_dense_linear(src_gguf.require_tensor(p + suf));
        mtp_bytes += dt.nbytes;
        return dt;
    };

    lw.hc_attn_norm        = up("hc_attn_norm.weight");
    lw.hc_attn_down_inject = upload_hc_tensor_q6k(src_gguf.require_tensor(p + "hc_attn_down_inject.weight"), false, cfg_.n_embd, cfg_.hc);
    mtp_bytes             += lw.hc_attn_down_inject.nbytes;
    lw.hc_attn_up          = upload_hc_tensor_q6k(src_gguf.require_tensor(p + "hc_attn_up.weight"), true, cfg_.n_embd, cfg_.hc);
    mtp_bytes             += lw.hc_attn_up.nbytes;
    lw.hc_ffn_norm         = up("hc_ffn_norm.weight");
    lw.hc_ffn_down_inject  = upload_hc_tensor_q6k(src_gguf.require_tensor(p + "hc_ffn_down_inject.weight"), false, cfg_.n_embd, cfg_.hc);
    mtp_bytes             += lw.hc_ffn_down_inject.nbytes;
    lw.hc_ffn_up           = upload_hc_tensor_q6k(src_gguf.require_tensor(p + "hc_ffn_up.weight"), true, cfg_.n_embd, cfg_.hc);
    mtp_bytes             += lw.hc_ffn_up.nbytes;
    lw.hc_up_interleaved   = (lw.hc_attn_up.type == GGMLType::Q6_K && lw.hc_ffn_up.type == GGMLType::Q6_K);

    lw.attn_q      = up_lin("attn_q.weight");
    lw.attn_k      = up("attn_k.weight");
    lw.attn_v      = up("attn_v.weight");
    lw.attn_output = up_lin("attn_output.weight");
    lw.attn_q_norm = up("attn_q_norm.weight");
    lw.attn_k_norm = up("attn_k_norm.weight");
    lw.idx_q_proj  = up("indexer.q_proj.weight");
    lw.idx_k_proj  = up("indexer.k_proj.weight");
    lw.idx_q_norm  = up("indexer.q_norm.weight");
    lw.idx_k_norm  = up("indexer.k_norm.weight");

    lw.ffn_gate_inp       = upload_tensor_as_q8_0(src_gguf.require_tensor(p + "ffn_gate_inp.weight"));
    mtp_bytes            += lw.ffn_gate_inp.nbytes;
    lw.ffn_gate_inp_shexp = up("ffn_gate_inp_shexp.weight");
    lw.ffn_gate_shexp     = up("ffn_gate_shexp.weight");
    lw.ffn_up_shexp       = up("ffn_up_shexp.weight");
    lw.ffn_down_shexp     = up("ffn_down_shexp.weight");

    lw.nextn_eh_proj      = up_lin("nextn.eh_proj.weight");
    lw.nextn_enorm        = up("nextn.enorm.weight");
    lw.nextn_hnorm        = up("nextn.hnorm.weight");
    lw.nextn_hc_head_norm = up("nextn.hc_head_norm.weight");
    lw.nextn_hc_head_down = upload_hc_head_q6k(src_gguf.require_tensor(p + "nextn.hc_head_down.weight"), true, false, cfg_.n_embd, cfg_.hc);
    mtp_bytes            += lw.nextn_hc_head_down.nbytes;
    lw.nextn_hc_head_up   = upload_hc_head_q6k(src_gguf.require_tensor(p + "nextn.hc_head_up.weight"), false, true, cfg_.n_embd, cfg_.hc);
    mtp_bytes            += lw.nextn_hc_head_up.nbytes;
    mtp_hc_head_q6k_      = (lw.nextn_hc_head_down.type == GGMLType::Q6_K && lw.nextn_hc_head_up.type == GGMLType::Q6_K);

    // Upload all 256 MTP experts directly to VRAM!
    const auto& tg = src_gguf.require_tensor(p + "ffn_gate_exps.weight");
    const auto& tu = src_gguf.require_tensor(p + "ffn_up_exps.weight");
    const auto& td = src_gguf.require_tensor(p + "ffn_down_exps.weight");
    lw.gu_type = tg.type;
    lw.down_type = td.type;
    lw.exp_gu_bytes   = ggml_row_bytes(tg.type, cfg_.n_embd) * cfg_.n_ff_exp;
    lw.exp_down_bytes = ggml_row_bytes(td.type, cfg_.n_ff_exp) * cfg_.n_embd;

    void *dg = nullptr, *du = nullptr, *dd = nullptr;
    HIP_CHECK(hipMalloc(&dg, tg.nbytes));
    HIP_CHECK(hipMalloc(&du, tu.nbytes));
    HIP_CHECK(hipMalloc(&dd, td.nbytes));
    HIP_CHECK(hipMemcpy(dg, tg.data, tg.nbytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(du, tu.data, tu.nbytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dd, td.data, td.nbytes, hipMemcpyHostToDevice));
    mtp_exp_vram_bufs_[0] = dg;
    mtp_exp_vram_bufs_[1] = du;
    mtp_exp_vram_bufs_[2] = dd;
    mtp_bytes += tg.nbytes + tu.nbytes + td.nbytes;

    // Store base pointers so shutdown can free? Actually store in h_exps[0] or keep them in DeviceTensor?
    // Let's attach them cleanly to d_exps and track in h_exps (and free via a small leak-free note, or reuse d_exps!)
    lw.h_exps.resize(cfg_.n_experts);
    for (int e = 0; e < cfg_.n_experts; ++e) {
        lw.h_exps[e].gate_ptr  = (uint8_t*)dg + (size_t)e * lw.exp_gu_bytes;
        lw.h_exps[e].up_ptr    = (uint8_t*)du + (size_t)e * lw.exp_gu_bytes;
        lw.h_exps[e].down_ptr  = (uint8_t*)dd + (size_t)e * lw.exp_down_bytes;
        lw.h_exps[e].gu_type   = (uint32_t)tg.type;
        lw.h_exps[e].down_type = (uint32_t)td.type;
        lw.h_exps[e].is_vram   = 1;
    }
    HIP_CHECK(hipMalloc(&lw.d_exps, sizeof(ExpertDesc) * cfg_.n_experts));
    HIP_CHECK(hipMemcpy(lw.d_exps, lw.h_exps.data(), sizeof(ExpertDesc) * cfg_.n_experts, hipMemcpyHostToDevice));
    fprintf(stderr, "[redqwen] Uploaded MTP blk.40 weights to VRAM: %.2f MiB (shared embd & lm_head!)\n",
            mtp_bytes / 1048576.0);
}

void RedQwenEngine::allocate_states_and_scratch() {
    states_.resize(cfg_.n_layers);
    size_t state_bytes = 0;
    // Only need draft_max slots because snapshot[B-1] is never written or read (rollback only runs when na < n_draft)!
    const int n_snap = has_mtp_ ? opts_.draft_max : 0;
    std::vector<RollbackEntry> h_rb_entries;
    h_rb_entries.reserve(64);

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto& ls = states_[il];
        if (cfg_.is_recr[il]) {
            size_t ssm_b  = (size_t)cfg_.ssm_dt_rank * cfg_.ssm_d_state * cfg_.ssm_d_state * sizeof(float);
            size_t conv_b = (size_t)(cfg_.ssm_conv_k - 1) * 8192 * sizeof(float);
            HIP_CHECK(hipMalloc(&ls.ssm_state, ssm_b));
            HIP_CHECK(hipMalloc(&ls.conv_state, conv_b));
            state_bytes += ssm_b + conv_b;
            if (n_snap > 0) {
                HIP_CHECK(hipMalloc(&ls.ssm_state_snap, ssm_b * n_snap));
                HIP_CHECK(hipMalloc(&ls.conv_state_snap, conv_b * n_snap));
                state_bytes += (ssm_b + conv_b) * n_snap;
                h_rb_entries.push_back({ls.ssm_state, ls.ssm_state_snap, (uint32_t)(ssm_b / sizeof(float)), 0});
                h_rb_entries.push_back({ls.conv_state, ls.conv_state_snap, (uint32_t)(conv_b / sizeof(float)), 0});
            }
        } else {
            size_t k_b    = (size_t)max_ctx_ * cfg_.n_head_kv * kv_cache_k_vec_bytes(opts_.kv_cache_type);
            size_t v_b    = (size_t)max_ctx_ * cfg_.n_head_kv * kv_cache_v_vec_bytes(opts_.kv_cache_type);
            size_t raw_b  = (size_t)1024 * cfg_.idx_head_dim * sizeof(float); // 1024-token ring buffer!
            size_t pool_b = (size_t)(max_ctx_ / 4 + 4) * cfg_.idx_head_dim * sizeof(float);
            HIP_CHECK(hipMalloc(&ls.k_cache, k_b));
            HIP_CHECK(hipMalloc(&ls.v_cache, v_b));
            HIP_CHECK(hipMalloc(&ls.idx_k_raw, raw_b));
            HIP_CHECK(hipMalloc(&ls.idx_k_pool, pool_b));
            state_bytes += k_b + v_b + raw_b + pool_b;
        }
        if (il == cfg_.ple_layer) {
            size_t ple_b = (size_t)9 * 8192 * sizeof(float);
            HIP_CHECK(hipMalloc(&ls.ple_conv_hist, ple_b));
            state_bytes += ple_b;
            if (n_snap > 0) {
                HIP_CHECK(hipMalloc(&ls.ple_conv_hist_snap, ple_b * n_snap));
                state_bytes += ple_b * n_snap;
                h_rb_entries.push_back({ls.ple_conv_hist, ls.ple_conv_hist_snap, (uint32_t)(ple_b / sizeof(float)), 0});
            }
        }
    }
    if (!h_rb_entries.empty()) {
        n_rollback_entries_ = (int)h_rb_entries.size();
        HIP_CHECK(hipMalloc(&d_rollback_table_, h_rb_entries.size() * sizeof(RollbackEntry)));
        HIP_CHECK(hipMemcpy(d_rollback_table_, h_rb_entries.data(), h_rb_entries.size() * sizeof(RollbackEntry), hipMemcpyHostToDevice));
    }

    if (has_mtp_) {
        size_t k_b    = (size_t)max_ctx_ * cfg_.n_head_kv * kv_cache_k_vec_bytes(opts_.kv_cache_type);
        size_t v_b    = (size_t)max_ctx_ * cfg_.n_head_kv * kv_cache_v_vec_bytes(opts_.kv_cache_type);
        size_t raw_b  = (size_t)1024 * cfg_.idx_head_dim * sizeof(float);
        size_t pool_b = (size_t)(max_ctx_ / 4 + 4) * cfg_.idx_head_dim * sizeof(float);
        HIP_CHECK(hipMalloc(&mtp_state_.k_cache, k_b));
        HIP_CHECK(hipMalloc(&mtp_state_.v_cache, v_b));
        HIP_CHECK(hipMalloc(&mtp_state_.idx_k_raw, raw_b));
        HIP_CHECK(hipMalloc(&mtp_state_.idx_k_pool, pool_b));
        state_bytes += k_b + v_b + raw_b + pool_b;
    }

    // Scratch buffers (lean, supports up to B=512 prefill chunks!)
    max_batch_ = 512;
    auto am = [&](float*& p, size_t n) { HIP_CHECK(hipMalloc(&p, n * sizeof(float))); };
    am(d_embd_in_,      (size_t)max_batch_ * 2048);
    am(d_ple_embd_,     (size_t)max_batch_ * 2048);
    am(d_res_hc_,       (size_t)max_batch_ * 8192);
    am(d_xn_,           (size_t)max_batch_ * 8192);
    am(d_hc_lo_inj_,    (size_t)max_batch_ * 260);
    am(d_hc_lo_,        (size_t)max_batch_ * 256);
    am(d_hc_inj_,       (size_t)max_batch_ * 4);
    am(d_hc_gate_,      (size_t)max_batch_ * 8192);
    am(d_mixed_,        (size_t)max_batch_ * 2048);
    am(d_block_out_,    (size_t)max_batch_ * 2048);
    am(d_qkvz_,         (size_t)max_batch_ * 12288);
    am(d_ba_,           (size_t)max_batch_ * 64);
    am(d_ssm_q_,        (size_t)max_batch_ * 2048);
    am(d_ssm_k_,        (size_t)max_batch_ * 2048);
    am(d_ssm_v_,        (size_t)max_batch_ * 4096);
    am(d_ssm_g_,        (size_t)max_batch_ * 32);
    am(d_ssm_beta_,     (size_t)max_batch_ * 32);
    am(d_ssm_normed_,   (size_t)max_batch_ * 4096);
    am(d_qsa_qfull_,    (size_t)max_batch_ * 8192);
    am(d_qsa_k_,        (size_t)max_batch_ * 512);
    am(d_qsa_v_,        (size_t)max_batch_ * 512);
    am(d_qsa_q_,        (size_t)max_batch_ * 4096);
    am(d_qsa_gate_,     (size_t)max_batch_ * 4096);
    am(d_qsa_out_,      (size_t)max_batch_ * 4096);
    am(d_qsa_partial_,  (size_t)max_batch_ * 16 * 4 * 258); // B=1 uses up to 16 splits, B>1 uses <= 4 splits!
    am(d_idx_k_,        (size_t)max_batch_ * 128);
    am(d_idx_q_raw_,    (size_t)max_batch_ * 512);
    am(d_idx_q_,        (size_t)max_batch_ * 512);
    am(d_idx_scores_,   (size_t)max_batch_ * (max_ctx_ / 4 + 4));
    HIP_CHECK(hipMalloc(&d_idx_topk_, (size_t)max_batch_ * 512 * sizeof(int32_t)));
    am(d_ple_key_,      (size_t)max_batch_ * 8192);
    am(d_ple_val_,      (size_t)max_batch_ * 2048);
    am(d_router_logits_,(size_t)max_batch_ * 256);
    am(d_moe_h_,        (size_t)512 * 512);
    am(d_moe_out_,      (size_t)max_batch_ * 2048);
    am(d_shexp_g_,      (size_t)max_batch_ * 512);
    am(d_shexp_u_,      (size_t)max_batch_ * 512);
    am(d_shexp_h_,      (size_t)max_batch_ * 512);
    am(d_shexp_out_,    (size_t)max_batch_ * 2048);
    am(d_shexp_gate_,   (size_t)max_batch_);
    am(d_logits_,       (size_t)8 * cfg_.n_vocab);
    HIP_CHECK(hipMalloc(&d_argmax_, 8 * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_argmax_prob_, 8 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_topk_, (size_t)8 * TOPK_K * sizeof(TopKItem)));
    penalty_cap_ = 4096;
    HIP_CHECK(hipMalloc(&d_penalty_entries_, penalty_cap_ * sizeof(PenaltyEntry)));
    am(d_mtp_eh_,       (size_t)8 * 4 * 4096);
    am(d_mtp_res_,      (size_t)8 * 8192);
    am(d_mtp_h_in_,     (size_t)8192);

    d_gemm_scratch_bytes_ = 64ULL * 1024 * 1024; // 64 MiB FP16 scratch for prefill GEMM
    HIP_CHECK(hipMalloc(&d_gemm_scratch_, d_gemm_scratch_bytes_));
    HIP_CHECK(hipMalloc(&d_gpu_moe_list_, sizeof(GpuMoeList)));
    HIP_CHECK(hipMalloc(&d_pf_groups_,  256 * sizeof(PrefillExpertGroup)));
    HIP_CHECK(hipMalloc(&d_pf_tids_,    (size_t)max_batch_ * 8 * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_pf_wts_,     (size_t)max_batch_ * 8 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pf_h_,       (size_t)max_batch_ * 8 * 512 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pf_cpu_out_, (size_t)max_batch_ * 2048 * sizeof(float)));

    // Pinned host staging + coherent mailbox + expert hit stats
    HIP_CHECK(hipHostMalloc(&h_embd_stage_,      (size_t)max_batch_ * 2048 * sizeof(float), hipHostMallocMapped));
    HIP_CHECK(hipHostMalloc(&h_mtp_feed_embd_,   (size_t)8 * 2048 * sizeof(float), hipHostMallocMapped));
    HIP_CHECK(hipHostMalloc(&h_ple_stage_,       (size_t)max_batch_ * 2048 * sizeof(float), hipHostMallocMapped));
    HIP_CHECK(hipHostMalloc(&h_argmax_stage_,      8 * sizeof(int32_t), hipHostMallocMapped));
    HIP_CHECK(hipHostMalloc(&h_argmax_prob_stage_, 8 * sizeof(float),   hipHostMallocMapped));
    HIP_CHECK(hipHostMalloc(&h_topk_stage_,        (size_t)8 * TOPK_K * sizeof(TopKItem), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_penalty_stage_,     penalty_cap_ * sizeof(PenaltyEntry),   hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_prefill_router_,  (size_t)max_batch_ * 256 * sizeof(float), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_prefill_x_,       (size_t)max_batch_ * 2048 * sizeof(float), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_prefill_moe_out_, (size_t)max_batch_ * 2048 * sizeof(float), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_mailbox_, sizeof(HybridMailbox), hipHostMallocMapped | hipHostMallocCoherent));
    std::memset((void*)h_mailbox_, 0, sizeof(HybridMailbox));
    HIP_CHECK(hipHostGetDevicePointer((void**)&d_mailbox_, h_mailbox_, 0));

    HIP_CHECK(hipHostMalloc(&h_dyn_, sizeof(DynamicStepParams), hipHostMallocMapped | hipHostMallocCoherent));
    std::memset((void*)h_dyn_, 0, sizeof(DynamicStepParams));
    HIP_CHECK(hipHostGetDevicePointer((void**)&d_dyn_, h_dyn_, 0));

    HIP_CHECK(hipHostMalloc(&h_dyn_feed_, sizeof(DynamicStepParams), hipHostMallocMapped | hipHostMallocCoherent));
    std::memset((void*)h_dyn_feed_, 0, sizeof(DynamicStepParams));
    HIP_CHECK(hipHostGetDevicePointer((void**)&d_dyn_feed_, h_dyn_feed_, 0));

    HIP_CHECK(hipHostMalloc(&h_exp_hits_, (size_t)cfg_.n_layers * cfg_.n_experts * sizeof(uint32_t),
                            hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(h_exp_hits_, 0, (size_t)cfg_.n_layers * cfg_.n_experts * sizeof(uint32_t));
    HIP_CHECK(hipHostGetDevicePointer((void**)&d_exp_hits_, h_exp_hits_, 0));

    // Pre-allocate internal kernel scratch buffers (so HIP Graph capture never calls hipMalloc!)
    hip_prealloc_scratch();

    fprintf(stderr, "[redqwen] Allocated KV+SSM+MTP states: %.2f MiB (ctx=%d, kv=%s)\n",
            state_bytes / 1048576.0, max_ctx_, kv_cache_type_name(opts_.kv_cache_type));
}

void RedQwenEngine::load_and_place_moe_experts() {
    size_t free_vram = 0, total_vram = 0;
    HIP_CHECK(hipMemGetInfo(&free_vram, &total_vram));
    size_t margin_bytes = (size_t)opts_.vram_margin_mib * 1024 * 1024;
    size_t vram_budget = (free_vram > margin_bytes) ? (free_vram - margin_bytes) : 0;

    // Collect expert sizes across all 40 layers
    struct ExpItem {
        int layer;
        int exp;
        size_t bytes;
        double score;
        bool in_vram = false;
    };
    std::vector<ExpItem> items;
    items.reserve(cfg_.n_layers * cfg_.n_experts);

    // Optional pre-calibrated frequency file
    std::vector<double> scores((size_t)cfg_.n_layers * cfg_.n_experts, 0.0);
    bool has_scores = false;
    if (!opts_.hot_experts_file.empty()) {
        std::ifstream fin(opts_.hot_experts_file);
        if (fin) {
            int l, e; double sc;
            while (fin >> l >> e >> sc) {
                if (l >= 0 && l < cfg_.n_layers && e >= 0 && e < cfg_.n_experts) {
                    scores[(size_t)l * cfg_.n_experts + e] = sc;
                    has_scores = true;
                }
            }
            fprintf(stderr, "[redqwen] Loaded hot-expert profile from %s\n", opts_.hot_experts_file.c_str());
        }
    }

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto& lw = layers_[il];
        std::string p = "blk." + std::to_string(il) + ".";
        const auto& tg = gguf_.require_tensor(p + "ffn_gate_exps.weight");
        const auto& td = gguf_.require_tensor(p + "ffn_down_exps.weight");
        lw.gu_type = tg.type;
        lw.down_type = td.type;
        lw.exp_gu_bytes   = ggml_row_bytes(tg.type, cfg_.n_embd) * cfg_.n_ff_exp;
        lw.exp_down_bytes = ggml_row_bytes(td.type, cfg_.n_ff_exp) * cfg_.n_embd;
        size_t bpe = lw.exp_gu_bytes * 2 + lw.exp_down_bytes;
        // Align each expert slot to 256 bytes for coalescing
        size_t aligned_bpe = (bpe + 255) & ~255ULL;
        for (int e = 0; e < cfg_.n_experts; ++e) {
            ExpItem it;
            it.layer = il;
            it.exp   = e;
            it.bytes = aligned_bpe;
            // Default: round-robin across layers (higher priority for lower exp index across all layers)
            // so EVERY layer gets ~50% VRAM + ~50% RAM!
            it.score = has_scores ? scores[(size_t)il * cfg_.n_experts + e]
                                  : (double)(cfg_.n_experts - e) * 100.0 + (double)(cfg_.n_layers - il);
            items.push_back(it);
        }
    }

    // Sort by descending priority score and greedily pack VRAM budget
    std::vector<size_t> order(items.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return items[a].score > items[b].score;
    });

    size_t vram_used = 0, ram_used = 0;
    int n_vram_exps = 0, n_ram_exps = 0;
    for (size_t idx : order) {
        if (vram_used + items[idx].bytes <= vram_budget) {
            items[idx].in_vram = true;
            vram_used += items[idx].bytes;
            ++n_vram_exps;
        } else {
            items[idx].in_vram = false;
            ram_used += items[idx].bytes;
            ++n_ram_exps;
        }
    }

    vram_expert_ratio_ = (float)n_vram_exps / (float)items.size();
    all_experts_in_vram_ = (n_ram_exps == 0);
    fprintf(stderr, "[redqwen] MoE Placement: %d/%zu experts in VRAM (%.2f GiB, %.1f%%), %d in pinned RAM (%.2f GiB)\n",
            n_vram_exps, items.size(), vram_used / 1073741824.0, vram_expert_ratio_ * 100.0f,
            n_ram_exps, ram_used / 1073741824.0);

    // Allocate VRAM pool and pinned host RAM pool (normal 4KB pages — NO MADV_HUGEPAGE compaction stalls!)
    d_moe_vram_bytes_ = vram_used;
    if (vram_used > 0) {
        HIP_CHECK(hipMalloc(&d_moe_vram_pool_, vram_used));
    }
    h_moe_pinned_bytes_ = (ram_used + 4095) & ~4095ULL;
    if (ram_used > 0) {
        if (posix_memalign(&h_moe_pinned_pool_, 4096, h_moe_pinned_bytes_) != 0) {
            throw std::runtime_error("Failed to allocate host RAM for MoE experts");
        }
    }

    // Stream each MoE tensor sequentially via pread() + POSIX_FADV_DONTNEED -> ~3 GB/s NVMe, zero page-cache bloat!
    auto t_copy0 = std::chrono::steady_clock::now();
    size_t vram_off = 0, ram_off = 0;
    size_t max_layer_vram_bytes = 0;
    for (int il = 0; il < cfg_.n_layers; ++il) {
        size_t lb = 0;
        for (int e = 0; e < cfg_.n_experts; ++e) {
            const auto& it = items[(size_t)il * cfg_.n_experts + e];
            if (it.in_vram) lb += it.bytes;
        }
        if (lb > max_layer_vram_bytes) max_layer_vram_bytes = lb;
    }
    uint8_t* layer_vram_stage = nullptr;
    if (max_layer_vram_bytes > 0) {
        HIP_CHECK(hipHostMalloc(&layer_vram_stage, max_layer_vram_bytes, hipHostMallocDefault));
    }
    std::vector<uint8_t> io_buf;
    std::vector<std::vector<size_t>> all_exp_off(cfg_.n_layers, std::vector<size_t>(cfg_.n_experts));
    std::vector<size_t> all_layer_vram_start(cfg_.n_layers, 0);

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto& lw = layers_[il];
        lw.h_exps.resize(cfg_.n_experts);

        std::string p = "blk." + std::to_string(il) + ".";
        const auto& tg = gguf_.require_tensor(p + "ffn_gate_exps.weight");
        const auto& tu = gguf_.require_tensor(p + "ffn_up_exps.weight");
        const auto& td = gguf_.require_tensor(p + "ffn_down_exps.weight");

        size_t layer_vram_start = vram_off;
        all_layer_vram_start[il] = layer_vram_start;
        size_t layer_vram_bytes = 0;
        auto& exp_local_off = all_exp_off[il];
        for (int e = 0; e < cfg_.n_experts; ++e) {
            const auto& it = items[(size_t)il * cfg_.n_experts + e];
            if (it.in_vram) {
                exp_local_off[e] = layer_vram_bytes;
                layer_vram_bytes += it.bytes;
                vram_off += it.bytes;
            } else {
                exp_local_off[e] = ram_off;
                ram_off += it.bytes;
            }
        }
        size_t max_t_bytes = std::max({tg.nbytes, tu.nbytes, td.nbytes});
        if (io_buf.size() < max_t_bytes) io_buf.resize(max_t_bytes);

        // Pass 1: Read gate_exps sequentially via pread
        gguf_.read_tensor_into(tg, io_buf.data(), true);
        for (int e = 0; e < cfg_.n_experts; ++e) {
            const auto& it = items[(size_t)il * cfg_.n_experts + e];
            const uint8_t* src = io_buf.data() + (size_t)e * lw.exp_gu_bytes;
            uint8_t* dst = it.in_vram ? (layer_vram_stage + exp_local_off[e])
                                      : ((uint8_t*)h_moe_pinned_pool_ + exp_local_off[e]);
            std::memcpy(dst, src, lw.exp_gu_bytes);
        }

        // Pass 2: Read up_exps sequentially via pread
        gguf_.read_tensor_into(tu, io_buf.data(), true);
        for (int e = 0; e < cfg_.n_experts; ++e) {
            const auto& it = items[(size_t)il * cfg_.n_experts + e];
            const uint8_t* src = io_buf.data() + (size_t)e * lw.exp_gu_bytes;
            uint8_t* dst = it.in_vram ? (layer_vram_stage + exp_local_off[e] + lw.exp_gu_bytes)
                                      : ((uint8_t*)h_moe_pinned_pool_ + exp_local_off[e] + lw.exp_gu_bytes);
            std::memcpy(dst, src, lw.exp_gu_bytes);
        }

        // Pass 3: Read down_exps sequentially via pread
        gguf_.read_tensor_into(td, io_buf.data(), true);
        for (int e = 0; e < cfg_.n_experts; ++e) {
            const auto& it = items[(size_t)il * cfg_.n_experts + e];
            const uint8_t* src = io_buf.data() + (size_t)e * lw.exp_down_bytes;
            uint8_t* dst = it.in_vram ? (layer_vram_stage + exp_local_off[e] + lw.exp_gu_bytes * 2)
                                      : ((uint8_t*)h_moe_pinned_pool_ + exp_local_off[e] + lw.exp_gu_bytes * 2);
            std::memcpy(dst, src, lw.exp_down_bytes);
        }

        // Single bulk H2D copy for all VRAM experts of this layer!
        if (layer_vram_bytes > 0) {
            HIP_CHECK(hipMemcpy((uint8_t*)d_moe_vram_pool_ + layer_vram_start,
                                layer_vram_stage, layer_vram_bytes, hipMemcpyHostToDevice));
        }
    }
    io_buf.clear(); io_buf.shrink_to_fit();
    if (layer_vram_stage) {
        HIP_CHECK(hipHostFree(layer_vram_stage));
        layer_vram_stage = nullptr;
    }
    double copy_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_copy0).count();
    fprintf(stderr, "[redqwen] Streamed %.2f GiB MoE weights in %.2f s\n",
            (vram_used + ram_used) / 1073741824.0, copy_sec);

    // Register populated host RAM pool with GPU for Zero-Copy PCIe 5.0 access!
    if (ram_used > 0) {
        auto t_reg0 = std::chrono::steady_clock::now();
        HIP_CHECK(hipHostRegister(h_moe_pinned_pool_, h_moe_pinned_bytes_, hipHostRegisterMapped));
        HIP_CHECK(hipHostGetDevicePointer(&d_moe_zc_pool_, h_moe_pinned_pool_, 0));
        double reg_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_reg0).count();
        fprintf(stderr, "[redqwen] hipHostRegister(%.2f GiB) took %.2f s\n",
                h_moe_pinned_bytes_ / 1073741824.0, reg_sec);
    }

    // Now fill descriptors for all 40 layers
    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto& lw = layers_[il];
        std::vector<ExpertDesc> d_desc_host(cfg_.n_experts);
        size_t layer_vram_start = all_layer_vram_start[il];
        const auto& exp_local_off = all_exp_off[il];

        for (int e = 0; e < cfg_.n_experts; ++e) {
            const auto& it = items[(size_t)il * cfg_.n_experts + e];
            if (it.in_vram) {
                uint8_t* base = (uint8_t*)d_moe_vram_pool_ + layer_vram_start + exp_local_off[e];
                d_desc_host[e].gate_ptr  = base;
                d_desc_host[e].up_ptr    = base + lw.exp_gu_bytes;
                d_desc_host[e].down_ptr  = base + lw.exp_gu_bytes * 2;
                d_desc_host[e].gu_type   = (uint32_t)lw.gu_type;
                d_desc_host[e].down_type = (uint32_t)lw.down_type;
                d_desc_host[e].is_vram   = 1;
                lw.h_exps[e] = d_desc_host[e];
            } else {
                uint8_t* h_base = (uint8_t*)h_moe_pinned_pool_ + exp_local_off[e];
                uint8_t* d_base = (uint8_t*)d_moe_zc_pool_     + exp_local_off[e];
                d_desc_host[e].gate_ptr  = d_base;
                d_desc_host[e].up_ptr    = d_base + lw.exp_gu_bytes;
                d_desc_host[e].down_ptr  = d_base + lw.exp_gu_bytes * 2;
                d_desc_host[e].gu_type   = (uint32_t)lw.gu_type;
                d_desc_host[e].down_type = (uint32_t)lw.down_type;
                d_desc_host[e].is_vram   = 0;

                lw.h_exps[e] = d_desc_host[e];
                lw.h_exps[e].gate_ptr = h_base;
                lw.h_exps[e].up_ptr   = h_base + lw.exp_gu_bytes;
                lw.h_exps[e].down_ptr = h_base + lw.exp_gu_bytes * 2;
            }
        }

        HIP_CHECK(hipMalloc(&lw.d_exps, sizeof(ExpertDesc) * cfg_.n_experts));
        HIP_CHECK(hipMemcpy(lw.d_exps, d_desc_host.data(), sizeof(ExpertDesc) * cfg_.n_experts, hipMemcpyHostToDevice));
    }
}

void RedQwenEngine::start_cpu_worker() {
    cpu_coord_stop_.store(false, std::memory_order_release);
    cpu_coord_thread_ = std::thread([this]() {
        pin_to_core0();
        uint32_t last_step = 0;
        CpuExpertTask tasks[64];
        while (!cpu_coord_stop_.load(std::memory_order_relaxed)) {
            uint32_t cur = __atomic_load_n(&h_mailbox_->gpu_ready, __ATOMIC_ACQUIRE);
            int spins = 0;
            while (cur == last_step) {
                if (cpu_coord_stop_.load(std::memory_order_relaxed)) return;
                if (spins < 50000) {
                    __builtin_ia32_pause();
                    ++spins;
                } else {
                    cpu_pool_->set_active(false);
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                cur = __atomic_load_n(&h_mailbox_->gpu_ready, __ATOMIC_ACQUIRE);
            }
            cpu_pool_->set_active(true);
            last_step = cur;

            int il      = h_mailbox_->layer_idx;
            int B       = h_mailbox_->batch_size;
            int n_tasks = h_mailbox_->n_cpu_tasks;
            if (n_tasks > 0 && il >= 0 && il < cfg_.n_layers) {
                const auto& h_exps = layers_[il].h_exps;
                for (int i = 0; i < n_tasks; ++i) {
                    int e = h_mailbox_->cpu_exp_ids[i];
                    tasks[i].gate_ptr  = h_exps[e].gate_ptr;
                    tasks[i].up_ptr    = h_exps[e].up_ptr;
                    tasks[i].down_ptr  = h_exps[e].down_ptr;
                    tasks[i].gu_type   = (GGMLType)h_exps[e].gu_type;
                    tasks[i].down_type = (GGMLType)h_exps[e].down_type;
                    tasks[i].weight    = h_mailbox_->cpu_weights[i];
                    tasks[i].tok_idx   = h_mailbox_->cpu_tok_ids[i];
                }
                if (B == 1) {
                    cpu_pool_->run_moe_single(h_mailbox_->x_in, h_mailbox_->cpu_out,
                                              tasks, n_tasks, cfg_.n_embd, cfg_.n_ff_exp);
                } else {
                    cpu_pool_->run_moe_batch(h_mailbox_->x_in, h_mailbox_->cpu_out, B,
                                             tasks, n_tasks, cfg_.n_embd, cfg_.n_ff_exp);
                }
            } else {
                std::memset(h_mailbox_->cpu_out, 0, (size_t)B * cfg_.n_embd * sizeof(float));
            }
            __atomic_store_n(&h_mailbox_->cpu_done, cur, __ATOMIC_RELEASE);
        }
    });
}

void RedQwenEngine::stop_cpu_worker() {
    cpu_coord_stop_.store(true, std::memory_order_release);
    if (cpu_coord_thread_.joinable()) cpu_coord_thread_.join();
}

void RedQwenEngine::reset_state() {
    pos_ = 0;
    token_history_.clear();
    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto& ls = states_[il];
        if (cfg_.is_recr[il]) {
            HIP_CHECK(hipMemsetAsync(ls.ssm_state, 0, (size_t)cfg_.ssm_dt_rank * cfg_.ssm_d_state * cfg_.ssm_d_state * 4, stream_));
            HIP_CHECK(hipMemsetAsync(ls.conv_state, 0, (size_t)(cfg_.ssm_conv_k - 1) * 8192 * 4, stream_));
        }
        if (il == cfg_.ple_layer) {
            HIP_CHECK(hipMemsetAsync(ls.ple_conv_hist, 0, (size_t)9 * 8192 * 4, stream_));
        }
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
}

static inline void dequant_embd_row_host(const void* base, GGMLType type, size_t row_idx, float* dst, int dim) {
    const size_t rb = ggml_row_bytes(type, (size_t)dim);
    const uint8_t* src = reinterpret_cast<const uint8_t*>(base) + row_idx * rb;
    switch (type) {
        case GGMLType::IQ4_NL: dequant_row_iq4_nl(reinterpret_cast<const block_iq4_nl*>(src), dst, dim); break;
        case GGMLType::BF16:   dequant_row_bf16(reinterpret_cast<const uint16_t*>(src), dst, dim); break;
        case GGMLType::F16:    dequant_row_f16(reinterpret_cast<const uint16_t*>(src), dst, dim); break;
        case GGMLType::Q8_0:   dequant_row_q8_0(reinterpret_cast<const block_q8_0*>(src), dst, dim); break;
        case GGMLType::F32:    std::memcpy(dst, src, (size_t)dim * sizeof(float)); break;
        default: throw std::runtime_error(std::string("Unsupported embedding type: ") + ggml_type_name(type));
    }
}

void RedQwenEngine::compute_token_embd_host(const int32_t* tokens, int B, float* h_out) {
    for (int b = 0; b < B; ++b) {
        int32_t tok = tokens[b];
        if (tok < 0 || tok >= cfg_.n_vocab) tok = 0;
        dequant_embd_row_host(h_tok_embd_, tok_embd_type_, (size_t)tok, h_out + (size_t)b * cfg_.n_embd, cfg_.n_embd);
    }
}

void RedQwenEngine::prefetch_ple_rows_host(const int32_t* tokens, int B, int pos_start, std::vector<uint32_t>& out_rows) {
    out_rows.clear();
    if (cfg_.ple_layer < 0 || h_ple_embd_ == nullptr) return;
    const int n_gram   = cfg_.ple_ngram_size;
    const int n_heads  = cfg_.ple_n_heads;
    const int per_gram = cfg_.ple_heads_per_ngram;
    const int eos      = cfg_.ple_eos_id;
    const int hdim     = cfg_.ple_head_dim;
    const size_t row_bytes = ggml_row_bytes(ple_embd_type_, (size_t)hdim);
    out_rows.resize((size_t)B * n_heads);

    for (int b = 0; b < B; ++b) {
        int p = pos_start + b;
        int64_t ctx[8];
        ctx[0] = tokens[b];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int prev_pos = p - s;
            int32_t t = -1;
            if (!cut && prev_pos >= 0) {
                if (prev_pos >= pos_start) t = tokens[prev_pos - pos_start];
                else if (prev_pos < (int)token_history_.size()) t = token_history_[prev_pos];
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * cfg_.ple_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= (uint64_t)ctx[j] * cfg_.ple_multipliers[j];
            }
            int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                int hi = base + g;
                uint32_t row = (uint32_t)(mixed % cfg_.ple_head_vocab_sizes[hi] + cfg_.ple_head_offsets[hi]);
                out_rows[(size_t)b * n_heads + hi] = row;
                // Fire asynchronous NVMe readahead at QD=16..64!
                uintptr_t addr = (uintptr_t)((const uint8_t*)h_ple_embd_ + (size_t)row * row_bytes);
                uintptr_t page = addr & ~4095ULL;
                madvise((void*)page, 4096, MADV_WILLNEED);
            }
        }
    }
}

void RedQwenEngine::gather_ple_embd_host(const std::vector<uint32_t>& rows, int B, float* h_out) {
    if (cfg_.ple_layer < 0 || h_ple_embd_ == nullptr || rows.empty()) return;
    const int n_heads = cfg_.ple_n_heads;
    const int hdim    = cfg_.ple_head_dim;
    for (int b = 0; b < B; ++b) {
        float* out_b = h_out + (size_t)b * (n_heads * hdim);
        for (int hi = 0; hi < n_heads; ++hi) {
            uint32_t row = rows[(size_t)b * n_heads + hi];
            dequant_embd_row_host(h_ple_embd_, ple_embd_type_, (size_t)row, out_b + hi * hdim, hdim);
        }
    }
}

void RedQwenEngine::compute_ple_embd_host(const int32_t* tokens, int B, int pos_start, float* h_out) {
    std::vector<uint32_t> rows;
    prefetch_ple_rows_host(tokens, B, pos_start, rows);
    gather_ple_embd_host(rows, B, h_out);
}

void RedQwenEngine::run_hc_mix(const LayerWeights& lw, bool is_ffn, const float* res_hc,
                               float* mixed_out, float* inject_out, int B, bool xn_pre_normed) {
    const auto& w_norm = is_ffn ? lw.hc_ffn_norm : lw.hc_attn_norm;
    const auto& w_di   = is_ffn ? lw.hc_ffn_down_inject : lw.hc_attn_down_inject;
    const auto& w_up   = is_ffn ? lw.hc_ffn_up : lw.hc_attn_up;
    int hc_dim = cfg_.hc * cfg_.n_embd;

    if (B <= 8 && (w_di.type == GGMLType::Q8_0 || w_di.type == GGMLType::Q6_K) &&
                  (w_up.type == GGMLType::Q8_0 || w_up.type == GGMLType::Q6_K)) {
        hip_hc_mix_fast(stream_, res_hc, (const float*)w_norm.ptr,
                        w_di.ptr, w_di.type, w_up.ptr, w_up.type, lw.hc_up_interleaved,
                        d_xn_, d_hc_lo_, mixed_out, inject_out,
                        cfg_.n_embd, cfg_.hc, cfg_.hc_lr, B, cfg_.rms_eps, xn_pre_normed);
        return;
    }

    hip_hc_norm(stream_, res_hc, (const float*)w_norm.ptr, d_xn_, cfg_.n_embd, cfg_.hc, B, cfg_.rms_eps);
    hip_linear(rocblas_, stream_, w_di.ptr, w_di.type, d_xn_, d_hc_lo_inj_,
               cfg_.hc_lr + cfg_.hc, hc_dim, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
    hip_hc_scale_silu_split(stream_, d_hc_lo_inj_, d_hc_lo_, inject_out, cfg_.hc_lr, cfg_.hc, B);
    hip_linear(rocblas_, stream_, w_up.ptr, w_up.type, d_hc_lo_, d_hc_gate_,
               hc_dim, cfg_.hc_lr, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
    hip_hc_pre_gated(stream_, d_xn_, d_hc_gate_, mixed_out, cfg_.n_embd, cfg_.hc, B, lw.hc_up_interleaved);
}

void RedQwenEngine::run_layer_ssm(int il, const float* x_in, float* out, int B, bool save_snap) {
    const auto& lw = layers_[il];
    auto& ls = states_[il];
    LinearGroupItem ssm_in[2] = {
        { lw.attn_qkv_gate.ptr,  lw.attn_qkv_gate.type,  d_qkvz_, 12288 },
        { lw.ssm_beta_alpha.ptr, lw.ssm_beta_alpha.type, d_ba_,   64    },
    };
    hip_linear_grouped(rocblas_, stream_, x_in, cfg_.n_embd, B, ssm_in, 2, d_gemm_scratch_, d_gemm_scratch_bytes_);

    hip_ssm_prep(stream_, d_qkvz_, d_ba_, (const float*)lw.ssm_conv1d.ptr,
                 (const float*)lw.ssm_dt_bias.ptr, (const float*)lw.ssm_a.ptr,
                 ls.conv_state, save_snap ? ls.conv_state_snap : nullptr,
                 d_ssm_q_, d_ssm_k_, d_ssm_v_, d_ssm_g_, d_ssm_beta_, B, cfg_.rms_eps);

    bool fuse_q8 = (B <= 8 && lw.ssm_out.type != GGMLType::BF16 && lw.ssm_out.type != GGMLType::F32);
    hip_gdn_and_norm(stream_, d_ssm_q_, d_ssm_k_, d_ssm_v_, d_ssm_g_, d_ssm_beta_,
                     d_qkvz_, (const float*)lw.ssm_norm.ptr,
                     ls.ssm_state, save_snap ? ls.ssm_state_snap : nullptr,
                     d_ssm_normed_, B, cfg_.rms_eps, fuse_q8);

    if (fuse_q8) {
        hip_linear_prequant(stream_, lw.ssm_out.ptr, lw.ssm_out.type, out, cfg_.n_embd, 4096, B);
    } else {
        hip_linear(rocblas_, stream_, lw.ssm_out.ptr, lw.ssm_out.type, d_ssm_normed_, out,
                   cfg_.n_embd, 4096, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
    }
}

void RedQwenEngine::run_layer_qsa(int il, const LayerWeights& lw, LayerState& ls,
                                  const float* x_in, float* out, int pos_start,
                                  const DynamicStepParams* d_dyn, int pool_bucket_max, int B) {
    (void)il;
    // 1. Grouped Q + K + V + Indexer K + Indexer Q (5 projections sharing x_in -> 1 launch!)
    LinearGroupItem qsa_in[5] = {
        { lw.attn_q.ptr,     lw.attn_q.type,     d_qsa_qfull_, cfg_.n_head * cfg_.head_dim * 2      },
        { lw.idx_k_proj.ptr, lw.idx_k_proj.type, d_idx_k_,     cfg_.idx_head_dim                    },
        { lw.idx_q_proj.ptr, lw.idx_q_proj.type, d_idx_q_raw_, cfg_.idx_n_head * cfg_.idx_head_dim  },
        { lw.attn_k.ptr,     lw.attn_k.type,     d_qsa_k_,     cfg_.n_head_kv * cfg_.head_dim       },
        { lw.attn_v.ptr,     lw.attn_v.type,     d_qsa_v_,     cfg_.n_head_kv * cfg_.head_dim       },
    };
    hip_linear_grouped(rocblas_, stream_, x_in, cfg_.n_embd, B, qsa_in, 5, d_gemm_scratch_, d_gemm_scratch_bytes_);

    hip_qsa_indexer_prep(stream_, d_idx_k_, d_idx_q_raw_,
                         (const float*)lw.idx_k_norm.ptr, (const float*)lw.idx_q_norm.ptr,
                         ls.idx_k_raw, ls.idx_k_pool, d_idx_q_,
                         pos_start, d_dyn, B, cfg_.rms_eps, cfg_.rope_theta);
    hip_qsa_indexer_topk(stream_, d_idx_q_, ls.idx_k_pool, d_idx_scores_, d_idx_topk_,
                         pos_start, d_dyn, pool_bucket_max, B);

    hip_qsa_qkv_prep(stream_, d_qsa_qfull_, d_qsa_k_, d_qsa_v_,
                     (const float*)lw.attn_q_norm.ptr, (const float*)lw.attn_k_norm.ptr,
                     d_qsa_q_, d_qsa_gate_, ls.k_cache, ls.v_cache, opts_.kv_cache_type,
                     pos_start, d_dyn, B, cfg_.rms_eps, cfg_.rope_theta);

    // 2. Flash-Decoding GQA + fused gate sigmoid (+ fused Q8_1 quant for decode!)
    float kq_scale = 1.0f / std::sqrt((float)cfg_.head_dim);
    bool fuse_q8 = (B <= 8 && lw.attn_output.type != GGMLType::BF16 && lw.attn_output.type != GGMLType::F32);
    hip_qsa_flash_attn(stream_, d_qsa_q_, d_qsa_gate_, ls.k_cache, ls.v_cache, opts_.kv_cache_type,
                       d_idx_topk_, d_qsa_out_, d_qsa_partial_, pos_start, d_dyn, B, kq_scale, fuse_q8);

    // 3. Output projection
    if (fuse_q8) {
        hip_linear_prequant(stream_, lw.attn_output.ptr, lw.attn_output.type, out,
                            cfg_.n_embd, cfg_.n_head * cfg_.head_dim, B);
    } else {
        hip_linear(rocblas_, stream_, lw.attn_output.ptr, lw.attn_output.type, d_qsa_out_, out,
                   cfg_.n_embd, cfg_.n_head * cfg_.head_dim, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
    }
}

void RedQwenEngine::run_layer_moe(int il, const LayerWeights& lw, const float* x_in,
                                  float* res_hc, const float* inject, int B, bool allow_hybrid_cpu,
                                  const DynamicStepParams* d_dyn, const float* next_norm_w) {
    // 1. Router logits [B, 256]
    hip_linear(rocblas_, stream_, lw.ffn_gate_inp.ptr, lw.ffn_gate_inp.type, x_in, d_router_logits_,
               cfg_.n_experts, cfg_.n_embd, B, d_gemm_scratch_, d_gemm_scratch_bytes_);

    if (B <= 8) {
        // Fast decode / MTP verification path: ZERO-SYNC Coherent Mailbox + GPU VRAM + Zero-Copy PCIe!
        bool use_mb = allow_hybrid_cpu && opts_.enable_hybrid_cpu && !all_experts_in_vram_ &&
                      (d_dyn != nullptr || opts_.cpu_ram_share > 0.0f);
        uint32_t step = (use_mb && d_dyn == nullptr) ? (++mailbox_step_) : 0;
        uint32_t* hits_ptr = (il < cfg_.n_layers) ? (d_exp_hits_ + (size_t)il * cfg_.n_experts) : nullptr;

        hip_moe_route_and_dispatch(stream_, d_router_logits_, x_in, lw.d_exps,
                                   d_gpu_moe_list_, d_moe_out_, use_mb ? d_mailbox_ : nullptr,
                                   step, d_dyn, (uint32_t)il, il, B, cfg_.n_embd,
                                   use_mb ? opts_.cpu_ram_share : 0.0f, hits_ptr);

        // GPU executes VRAM experts + GPU-assigned Zero-Copy RAM experts IN PARALLEL with CPU!
        // Reuse x_q8 already quantized by Q8_0 router GEMV (eliminates 40 k_quant_q8_1 launches/tok!)
        bool x_q8_ready = (lw.ffn_gate_inp.type == GGMLType::Q8_0 && cfg_.n_experts >= 256);
        hip_moe_gpu_exec(stream_, x_in, lw.d_exps, d_gpu_moe_list_,
                         d_moe_h_, d_moe_out_, B, cfg_.n_embd, cfg_.n_ff_exp, x_q8_ready);

        // GPU also computes Shared Expert IN PARALLEL with CPU (fused 2-launch kernel!)
        hip_shexp_fused(stream_, x_in,
                        lw.ffn_gate_shexp.ptr, lw.ffn_gate_shexp.type,
                        lw.ffn_up_shexp.ptr,   lw.ffn_up_shexp.type,
                        lw.ffn_down_shexp.ptr, lw.ffn_down_shexp.type,
                        (const float*)lw.ffn_gate_inp_shexp.ptr,
                        d_shexp_h_, d_shexp_gate_, d_shexp_out_,
                        cfg_.n_embd, cfg_.n_ff_shexp, B);

        // Fused HC combine (+ optional next-layer hc_norm + Q8_1 quant): waits for CPU mailbox (if used) and adds gpu_moe + shexp + cpu_moe into res_hc!
        hip_hc_combine(stream_, res_hc, d_moe_out_, d_shexp_out_, inject,
                       use_mb ? d_mailbox_ : nullptr, step, d_dyn, (uint32_t)il, cfg_.n_embd, cfg_.hc, B,
                       next_norm_w, next_norm_w ? d_xn_ : nullptr, cfg_.rms_eps,
                       use_mb ? &d_gpu_moe_list_->skip_step : nullptr);
        return;
    }

    // Prefill path (B > 8): chunked GPU + CPU batched MoE with expert deduplication!
    // Compute shared expert on GPU first (uses fast rocBLAS FP16!)
    hip_linear(rocblas_, stream_, lw.ffn_gate_shexp.ptr, lw.ffn_gate_shexp.type, x_in, d_shexp_g_,
               cfg_.n_ff_shexp, cfg_.n_embd, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
    hip_linear(rocblas_, stream_, lw.ffn_up_shexp.ptr, lw.ffn_up_shexp.type, x_in, d_shexp_u_,
               cfg_.n_ff_shexp, cfg_.n_embd, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
    hip_shexp_silu_mul(stream_, d_shexp_g_, d_shexp_u_, d_shexp_h_, B * cfg_.n_ff_shexp);
    hip_linear(rocblas_, stream_, lw.ffn_down_shexp.ptr, lw.ffn_down_shexp.type, d_shexp_h_, d_shexp_out_,
               cfg_.n_embd, cfg_.n_ff_shexp, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
    hip_linear(rocblas_, stream_, lw.ffn_gate_inp_shexp.ptr, lw.ffn_gate_inp_shexp.type, x_in, d_shexp_gate_,
               1, cfg_.n_embd, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
    hip_shexp_gate_apply(stream_, d_shexp_out_, d_shexp_gate_, cfg_.n_embd, B);

    // Copy router logits (and x_in only if hybrid CPU prefill can run) to pinned host staging
    HIP_CHECK(hipMemcpyAsync(h_prefill_router_, d_router_logits_, (size_t)B * cfg_.n_experts * 4, hipMemcpyDeviceToHost, stream_));
    if (opts_.enable_hybrid_cpu && !all_experts_in_vram_) {
        HIP_CHECK(hipMemcpyAsync(h_prefill_x_, x_in, (size_t)B * cfg_.n_embd * 4, hipMemcpyDeviceToHost, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));

    // Top-8 routing on host + split into GPU groups (ALL VRAM experts + low-count RAM Zero-Copy!) and CPU tasks!
    std::vector<std::vector<std::pair<int, float>>> exp_groups(cfg_.n_experts);
    for (int b = 0; b < B; ++b) {
        const float* rl = h_prefill_router_ + (size_t)b * cfg_.n_experts;
        float mx = rl[0];
        for (int e = 1; e < cfg_.n_experts; ++e) if (rl[e] > mx) mx = rl[e];
        float probs[256], sum = 0.0f;
        for (int e = 0; e < cfg_.n_experts; ++e) { probs[e] = std::exp(rl[e] - mx); sum += probs[e]; }
        float inv_s = 1.0f / sum;
        for (int e = 0; e < cfg_.n_experts; ++e) probs[e] *= inv_s;

        int top_i[8]; float top_v[8];
        for (int k = 0; k < 8; ++k) { top_i[k] = -1; top_v[k] = -1.0f; }
        for (int e = 0; e < cfg_.n_experts; ++e) {
            float p = probs[e];
            if (p > top_v[7]) {
                int pos = 7;
                while (pos > 0 && p > top_v[pos - 1]) {
                    top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos;
                }
                top_v[pos] = p; top_i[pos] = e;
            }
        }
        float wn = 0.0f; for (int k = 0; k < 8; ++k) wn += top_v[k];
        float inv_w = wn > 0.0f ? 1.0f / wn : 0.125f;

        for (int k = 0; k < 8; ++k) {
            int e = top_i[k];
            float wt = top_v[k] * inv_w;
            if (il < cfg_.n_layers) h_exp_hits_[(size_t)il * cfg_.n_experts + e] += 1;
            exp_groups[e].push_back({b, wt});
        }
    }

    // Partition active experts:
    // - ALL VRAM experts + HEAVIEST RAM experts -> GPU!
    //   * count <= 64 -> zero-LDS pre-quantized k_moe_prefill_gu/down (L2/Infinity-Cache hit!)
    //   * count >  64 -> single-read FP16 dequant + rocBLAS Tensor-Core GEMM!
    // - LIGHTEST ~12.5% of RAM pairs -> CPU Zen 5 AVX-512 in parallel (hidden inside GPU window!)
    std::vector<int> active_ram_exps;
    std::vector<PrefillExpertGroup> gpu_small_groups, gpu_large_groups;
    std::vector<int32_t> gpu_tids;
    std::vector<float>   gpu_wts;
    gpu_small_groups.reserve(cfg_.n_experts);
    gpu_large_groups.reserve(cfg_.n_experts);
    gpu_tids.reserve(B * 8);
    gpu_wts.reserve(B * 8);

    auto add_gpu_exp = [&](int e) {
        const auto& grp = exp_groups[e];
        if (grp.empty()) return;
        PrefillExpertGroup pg;
        pg.exp_id = e;
        pg.start  = (int32_t)gpu_tids.size();
        pg.count  = (int32_t)grp.size();
        pg.pad    = 0;
        if (pg.count <= 64) gpu_small_groups.push_back(pg);
        else                gpu_large_groups.push_back(pg);
        for (const auto& pr : grp) {
            gpu_tids.push_back(pr.first);
            gpu_wts.push_back(pr.second);
        }
    };

    for (int e = 0; e < cfg_.n_experts; ++e) {
        if (exp_groups[e].empty()) continue;
        if (lw.h_exps[e].is_vram) add_gpu_exp(e);
        else active_ram_exps.push_back(e);
    }

    // Sort active RAM experts by ASCENDING token count: lightest go to CPU (small FLOPs, runs in parallel!),
    // heaviest go to GPU rocBLAS Tensor Cores (26.6 TFLOPS, 1 single PCIe read!)
    std::sort(active_ram_exps.begin(), active_ram_exps.end(), [&](int a, int b) {
        return exp_groups[a].size() < exp_groups[b].size();
    });

    // Give CPU up to ~12.5% of RAM pairs so CPU finishes strictly inside GPU's PCIe+GEMM window!
    size_t total_ram_pairs = 0;
    for (int e : active_ram_exps) total_ram_pairs += exp_groups[e].size();
    size_t cpu_pair_budget = opts_.enable_hybrid_cpu ? (total_ram_pairs / 8) : 0;

    std::vector<CpuExpertTask> ram_tasks;
    ram_tasks.reserve(cpu_pair_budget + 64);
    for (int e : active_ram_exps) {
        const auto& grp = exp_groups[e];
        if (ram_tasks.size() + grp.size() <= cpu_pair_budget) {
            const auto& ed = lw.h_exps[e];
            for (const auto& pr : grp) {
                ram_tasks.push_back({ed.gate_ptr, ed.up_ptr, ed.down_ptr,
                                     (GGMLType)ed.gu_type, (GGMLType)ed.down_type, pr.second, pr.first});
            }
        } else {
            add_gpu_exp(e);
        }
    }

    // Launch GPU VRAM + Zero-Copy MoE asynchronously!
    static bool prof_pf = (std::getenv("REDQWEN_PROFILE_PREFILL") != nullptr);
    auto t_gpu0 = std::chrono::steady_clock::now();
    HIP_CHECK(hipMemsetAsync(d_moe_out_, 0, (size_t)B * cfg_.n_embd * sizeof(float), stream_));
    if (!gpu_tids.empty()) {
        HIP_CHECK(hipMemcpyAsync(d_pf_tids_, gpu_tids.data(), gpu_tids.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_pf_wts_,  gpu_wts.data(),  gpu_wts.size() * sizeof(float), hipMemcpyHostToDevice, stream_));
    }
    if (!gpu_small_groups.empty()) {
        HIP_CHECK(hipMemcpyAsync(d_pf_groups_, gpu_small_groups.data(), gpu_small_groups.size() * sizeof(PrefillExpertGroup), hipMemcpyHostToDevice, stream_));
        hip_moe_prefill_vram(stream_, x_in, lw.d_exps, d_pf_groups_, d_pf_tids_, d_pf_wts_,
                             (int)gpu_small_groups.size(), (int)gpu_tids.size(), d_pf_h_, d_moe_out_,
                             B, cfg_.n_embd, cfg_.n_ff_exp, /*zero_out=*/false);
    }
    for (const auto& pg : gpu_large_groups) {
        ExpertDesc dev_ed = lw.h_exps[pg.exp_id];
        if (!dev_ed.is_vram) {
            size_t off = (const uint8_t*)dev_ed.gate_ptr - (const uint8_t*)h_moe_pinned_pool_;
            uint8_t* zp = (uint8_t*)d_moe_zc_pool_ + off;
            dev_ed.gate_ptr = zp;
            dev_ed.up_ptr   = zp + lw.exp_gu_bytes;
            dev_ed.down_ptr = zp + lw.exp_gu_bytes * 2;
        }
        hip_moe_prefill_gemm_expert(rocblas_, stream_, x_in, dev_ed,
                                    d_pf_tids_ + pg.start, d_pf_wts_ + pg.start, pg.count,
                                    d_moe_out_, d_gemm_scratch_, d_gemm_scratch_bytes_,
                                    cfg_.n_embd, cfg_.n_ff_exp);
    }

    // SIMULTANEOUSLY execute CPU RAM experts with Zen 5 AVX-512 VNNI!
    double cpu_ms = 0.0;
    if (!ram_tasks.empty()) {
        auto tc0 = std::chrono::steady_clock::now();
        cpu_pool_->set_active(true);
        cpu_pool_->run_moe_batch(h_prefill_x_, h_prefill_moe_out_, B,
                                 ram_tasks.data(), (int)ram_tasks.size(), cfg_.n_embd, cfg_.n_ff_exp);
        cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        HIP_CHECK(hipMemcpyAsync(d_pf_cpu_out_, h_prefill_moe_out_, (size_t)B * cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));
        hip_hc_combine(stream_, res_hc, d_moe_out_, d_shexp_out_, inject, nullptr, 0, nullptr, 0, cfg_.n_embd, cfg_.hc, B);
        hip_hc_combine(stream_, res_hc, d_pf_cpu_out_, nullptr, inject, nullptr, 0, nullptr, 0, cfg_.n_embd, cfg_.hc, B);
    } else {
        hip_hc_combine(stream_, res_hc, d_moe_out_, d_shexp_out_, inject, nullptr, 0, nullptr, 0, cfg_.n_embd, cfg_.hc, B);
    }
    if (prof_pf && il == 5) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gpu0).count();
        fprintf(stderr, "  [pf-prof L%d] gpu_small=%zu gpu_large=%zu (pairs=%zu) cpu_tasks=%zu | cpu=%.2fms tot_moe_wall=%.2fms\n",
                il, gpu_small_groups.size(), gpu_large_groups.size(), gpu_tids.size(), ram_tasks.size(), cpu_ms, tot_ms);
    }
}

void RedQwenEngine::apply_penalties_device(const PenaltySpec* penalties) {
    if (!penalties || penalties->n_entries <= 0 || !penalties->entries) return;
    size_t n = (size_t)penalties->n_entries;
    if (n > penalty_cap_) {
        if (d_penalty_entries_) (void)hipFree(d_penalty_entries_);
        if (h_penalty_stage_)   (void)hipHostFree(h_penalty_stage_);
        penalty_cap_ = n * 2;
        HIP_CHECK(hipMalloc(&d_penalty_entries_, penalty_cap_ * sizeof(PenaltyEntry)));
        HIP_CHECK(hipHostMalloc(&h_penalty_stage_, penalty_cap_ * sizeof(PenaltyEntry), hipHostMallocDefault));
    }
    std::memcpy(h_penalty_stage_, penalties->entries, n * sizeof(PenaltyEntry));
    HIP_CHECK(hipMemcpyAsync(d_penalty_entries_, h_penalty_stage_, n * sizeof(PenaltyEntry), hipMemcpyHostToDevice, stream_));
    hip_apply_penalties(stream_, d_logits_, cfg_.n_vocab, d_penalty_entries_, penalties->n_entries,
                        penalties->repeat_penalty, penalties->frequency_penalty, penalties->presence_penalty);
}

void RedQwenEngine::emit_trunk_and_head(int B, int pos_start, bool compute_logits, bool all_logits,
                                        bool save_snap, const DynamicStepParams* d_dyn, int pool_bucket_max,
                                        bool want_topk) {
    // Upload embd (and PLE when capturing graph)
    HIP_CHECK(hipMemcpyAsync(d_embd_in_, h_embd_stage_, (size_t)B * cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));
    if (d_dyn != nullptr && cfg_.ple_layer >= 0) {
        HIP_CHECK(hipMemcpyAsync(d_ple_embd_, h_ple_stage_, (size_t)B * cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));
    }

    hip_hc_init(stream_, d_embd_in_, d_res_hc_, cfg_.n_embd, cfg_.hc, B);

    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        auto& ls = states_[il];

        if (lw.has_ple) {
            LinearGroupItem ple_in[2] = {
                { lw.ple_key.ptr,   lw.ple_key.type,   d_ple_key_, cfg_.hc * cfg_.n_embd },
                { lw.ple_value.ptr, lw.ple_value.type, d_ple_val_, cfg_.n_embd           },
            };
            hip_linear_grouped(rocblas_, stream_, d_ple_embd_, cfg_.n_embd, B, ple_in, 2, d_gemm_scratch_, d_gemm_scratch_bytes_);
            hip_ple_apply(stream_, d_res_hc_, d_ple_key_, d_ple_val_,
                          (const float*)lw.ple_norm_key.ptr,
                          (const float*)lw.ple_norm_query.ptr,
                          (const float*)lw.ple_norm_conv.ptr,
                          lw.ple_conv1d.ptr, lw.ple_conv1d.type,
                          ls.ple_conv_hist,
                          save_snap ? ls.ple_conv_hist_snap : nullptr,
                          cfg_.n_embd, cfg_.hc, B, cfg_.rms_eps);
        }

        bool attn_pre_normed = (B <= 8 && il > 0 && !lw.has_ple);
        run_hc_mix(lw, false, d_res_hc_, d_mixed_, d_hc_inj_, B, attn_pre_normed);
        if (lw.is_recr) {
            run_layer_ssm(il, d_mixed_, d_block_out_, B, save_snap);
        } else {
            run_layer_qsa(il, lw, ls, d_mixed_, d_block_out_, pos_start, d_dyn, pool_bucket_max, B);
        }
        bool fuse_ffn_norm = (B <= 8);
        hip_hc_combine(stream_, d_res_hc_, d_block_out_, nullptr, d_hc_inj_, nullptr, 0, nullptr, 0, cfg_.n_embd, cfg_.hc, B,
                       fuse_ffn_norm ? (const float*)lw.hc_ffn_norm.ptr : nullptr, fuse_ffn_norm ? d_xn_ : nullptr, cfg_.rms_eps);

        run_hc_mix(lw, true, d_res_hc_, d_mixed_, d_hc_inj_, B, fuse_ffn_norm);
        const bool fuse_head_norm = (il + 1 == cfg_.n_layers && compute_logits && B <= 8 && (all_logits || B == 1) && hc_head_q6k_);
        const float* next_attn_norm = (B <= 8 && il + 1 < cfg_.n_layers && !layers_[il + 1].has_ple)
                                    ? (const float*)layers_[il + 1].hc_attn_norm.ptr
                                    : (fuse_head_norm ? (const float*)d_hc_head_norm_.ptr : nullptr);
        run_layer_moe(il, lw, d_mixed_, d_res_hc_, d_hc_inj_, B, true, d_dyn, next_attn_norm);
    }

    if (!compute_logits) return;

    int n_out = all_logits ? B : 1;
    const float* head_in = all_logits ? d_res_hc_ : (d_res_hc_ + (size_t)(B - 1) * 8192);
    int hc_dim = cfg_.hc * cfg_.n_embd;

    if (n_out <= 8 && hc_head_q6k_) {
        bool head_pre_normed = (B <= 8 && (all_logits || B == 1));
        hip_hc_mix_fast(stream_, head_in, (const float*)d_hc_head_norm_.ptr,
                        d_hc_head_down_.ptr, d_hc_head_down_.type,
                        d_hc_head_up_.ptr, d_hc_head_up_.type, true,
                        d_xn_, d_hc_lo_, d_mixed_, d_hc_inj_,
                        cfg_.n_embd, cfg_.hc, cfg_.hc_lr, n_out, cfg_.rms_eps, head_pre_normed);
    } else {
        hip_hc_norm(stream_, head_in, (const float*)d_hc_head_norm_.ptr, d_xn_, cfg_.n_embd, cfg_.hc, n_out, cfg_.rms_eps);
        hip_linear(rocblas_, stream_, d_hc_head_down_.ptr, d_hc_head_down_.type, d_xn_, d_hc_lo_,
                   cfg_.hc_lr, hc_dim, n_out, d_gemm_scratch_, d_gemm_scratch_bytes_);
        hip_scale_silu(stream_, d_hc_lo_, n_out * cfg_.hc_lr, 1.0f / (float)cfg_.hc);
        hip_linear(rocblas_, stream_, d_hc_head_up_.ptr, d_hc_head_up_.type, d_hc_lo_, d_hc_gate_,
                   hc_dim, cfg_.hc_lr, n_out, d_gemm_scratch_, d_gemm_scratch_bytes_);
        hip_hc_pre_gated(stream_, d_xn_, d_hc_gate_, d_mixed_, cfg_.n_embd, cfg_.hc, n_out, hc_head_q6k_);
    }

    hip_linear(rocblas_, stream_, d_output_.ptr, d_output_.type, d_mixed_, d_logits_,
               cfg_.n_vocab, cfg_.n_embd, n_out, d_gemm_scratch_, d_gemm_scratch_bytes_);
    if (want_topk) {
        hip_topk64(stream_, d_logits_, d_topk_, d_argmax_, cfg_.n_vocab, n_out);
        HIP_CHECK(hipMemcpyAsync(h_topk_stage_, d_topk_, (size_t)n_out * TOPK_K * sizeof(TopKItem), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, n_out * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    } else {
        hip_argmax(stream_, d_logits_, d_argmax_, cfg_.n_vocab, n_out);
        HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, n_out * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    }
}

void RedQwenEngine::forward(
    const int32_t* tokens,
    int B,
    bool compute_logits,
    bool all_logits,
    bool save_mtp_snapshots,
    float* h_logits_out,
    int32_t* h_argmax_out,
    float* d_h_nextn_out,
    TopKItem* h_topk_out,
    const PenaltySpec* penalties) {
    if (B <= 0) return;

    if (B > max_batch_) {
        for (int off = 0; off < B; off += max_batch_) {
            int chunk = std::min(max_batch_, B - off);
            bool is_last = (off + chunk == B);
            forward(tokens + off, chunk,
                    is_last ? compute_logits : false,
                    all_logits,
                    false,
                    is_last ? h_logits_out : nullptr,
                    is_last ? h_argmax_out : nullptr,
                    is_last ? d_h_nextn_out : nullptr,
                    is_last ? h_topk_out : nullptr,
                    is_last ? penalties : nullptr);
        }
        return;
    }

    const int pos_start = pos_;
    if (pos_start + B > max_ctx_) {
        throw std::runtime_error("Context length exceeded max_ctx");
    }

    // Record token history
    if ((int)token_history_.size() < pos_start + B) token_history_.resize(pos_start + B);
    for (int b = 0; b < B; ++b) token_history_[pos_start + b] = tokens[b];

    const bool has_pen = (penalties != nullptr && penalties->n_entries > 0);

    // Fast HIP Graph path for decode (B=1) and variable-length MTP / Prompt-Lookup verify (B=1..6)!
    if (enable_hip_graphs_ && compute_logits && (B >= 1 && B <= 6) && pos_start > 0) {
        // Compute embeddings + parallel QD=16 PLE upfront
        compute_token_embd_host(tokens, B, h_embd_stage_);
        compute_ple_embd_host(tokens, B, pos_start, h_ple_stage_);

        // Choose pool bucket: 0 if dense (< 2048), else power-of-2 bucket >= (pos_start + B) / 4
        int pool_bucket = 0;
        if (pos_start + B - 1 >= 2048) {
            int need = (pos_start + B) / 4 + 1;
            pool_bucket = 1024;
            while (pool_bucket < need) pool_bucket <<= 1;
        }

        const bool topk_in_graph = (h_topk_out != nullptr && !has_pen);

        // Lookup or capture HIP Graph!
        hipGraphExec_t exec = nullptr;
        for (const auto& g : graph_cache_) {
            if (g.B == B && g.save_snap == save_mtp_snapshots &&
                g.all_logits == all_logits && g.pool_bucket == pool_bucket &&
                g.want_topk == topk_in_graph) {
                exec = g.exec;
                break;
            }
        }
        if (exec == nullptr) {
            // Capture the ENTIRE 40-layer forward + head + argmax/topk into ONE HIP Graph!
            hipGraph_t graph = nullptr;
            HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
            emit_trunk_and_head(B, pos_start, true, all_logits, save_mtp_snapshots, d_dyn_, pool_bucket, topk_in_graph);
            HIP_CHECK(hipStreamEndCapture(stream_, &graph));
            HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(graph));
            graph_cache_.push_back({B, save_mtp_snapshots, all_logits, pool_bucket, topk_in_graph, exec});
            fprintf(stderr, "[redqwen] Captured HIP Graph (B=%d, snap=%d, all_log=%d, pools=%d, topk=%d)\n",
                    B, (int)save_mtp_snapshots, (int)all_logits, pool_bucket, (int)topk_in_graph);
        }

        // Update dynamic params in coherent mapped memory and launch ONE graph!
        h_dyn_->pos_start     = pos_start;
        h_dyn_->step_base     = mailbox_step_ + 1;
        h_dyn_->cpu_ram_share = opts_.cpu_ram_share;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (opts_.enable_hybrid_cpu && !all_experts_in_vram_) mailbox_step_ += cfg_.n_layers;

        HIP_CHECK(hipGraphLaunch(exec, stream_));

        pos_ += B;
        last_forward_B_ = B;
        int n_out = all_logits ? B : 1;
        if (d_h_nextn_out != nullptr) {
            HIP_CHECK(hipMemcpyAsync(d_h_nextn_out, d_res_hc_, (size_t)B * 8192 * 4, hipMemcpyDeviceToDevice, stream_));
        }
        if (has_pen) {
            apply_penalties_device(penalties);
            if (h_topk_out != nullptr) {
                hip_topk64(stream_, d_logits_, d_topk_, d_argmax_, cfg_.n_vocab, n_out);
                HIP_CHECK(hipMemcpyAsync(h_topk_stage_, d_topk_, (size_t)n_out * TOPK_K * sizeof(TopKItem), hipMemcpyDeviceToHost, stream_));
                if (h_argmax_out) {
                    HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, n_out * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
                }
            }
        }
        if (h_logits_out != nullptr) {
            HIP_CHECK(hipMemcpyAsync(h_logits_out, d_logits_, (size_t)n_out * cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToHost, stream_));
        }
        HIP_CHECK(hipStreamSynchronize(stream_));
        if (h_topk_out != nullptr) {
            std::memcpy(h_topk_out, h_topk_stage_, (size_t)n_out * TOPK_K * sizeof(TopKItem));
        }
        if (h_argmax_out) {
            std::memcpy(h_argmax_out, h_argmax_stage_, n_out * sizeof(int32_t));
        }
        return;
    }

    // Eager path (prefill, first step to warm lazy buffers, or non-standard B)
    compute_token_embd_host(tokens, B, h_embd_stage_);
    std::vector<uint32_t> ple_rows;
    prefetch_ple_rows_host(tokens, B, pos_start, ple_rows);

    HIP_CHECK(hipMemcpyAsync(d_embd_in_, h_embd_stage_, (size_t)B * cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));
    hip_hc_init(stream_, d_embd_in_, d_res_hc_, cfg_.n_embd, cfg_.hc, B);

    static bool prof_pf = (std::getenv("REDQWEN_PROFILE_PREFILL") != nullptr);
    double ms_ple = 0, ms_ssm = 0, ms_qsa = 0, ms_moe = 0;
    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        auto& ls = states_[il];
        auto t0 = std::chrono::steady_clock::now();

        if (lw.has_ple) {
            gather_ple_embd_host(ple_rows, B, h_ple_stage_);
            HIP_CHECK(hipMemcpyAsync(d_ple_embd_, h_ple_stage_, (size_t)B * cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));
            hip_linear(rocblas_, stream_, lw.ple_key.ptr, lw.ple_key.type, d_ple_embd_, d_ple_key_,
                       cfg_.hc * cfg_.n_embd, cfg_.n_embd, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
            hip_linear(rocblas_, stream_, lw.ple_value.ptr, lw.ple_value.type, d_ple_embd_, d_ple_val_,
                       cfg_.n_embd, cfg_.n_embd, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
            hip_ple_apply(stream_, d_res_hc_, d_ple_key_, d_ple_val_,
                          (const float*)lw.ple_norm_key.ptr,
                          (const float*)lw.ple_norm_query.ptr,
                          (const float*)lw.ple_norm_conv.ptr,
                          lw.ple_conv1d.ptr, lw.ple_conv1d.type,
                          ls.ple_conv_hist,
                          save_mtp_snapshots ? ls.ple_conv_hist_snap : nullptr,
                          cfg_.n_embd, cfg_.hc, B, cfg_.rms_eps);
            if (prof_pf && B >= 64) { HIP_CHECK(hipStreamSynchronize(stream_)); ms_ple += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); t0 = std::chrono::steady_clock::now(); }
        }

        bool attn_pre_normed = (B <= 8 && il > 0 && !lw.has_ple);
        run_hc_mix(lw, false, d_res_hc_, d_mixed_, d_hc_inj_, B, attn_pre_normed);
        if (lw.is_recr) {
            run_layer_ssm(il, d_mixed_, d_block_out_, B, save_mtp_snapshots);
        } else {
            run_layer_qsa(il, lw, ls, d_mixed_, d_block_out_, pos_start, nullptr, 0, B);
        }
        bool fuse_ffn_norm = (B <= 8);
        hip_hc_combine(stream_, d_res_hc_, d_block_out_, nullptr, d_hc_inj_, nullptr, 0, nullptr, 0, cfg_.n_embd, cfg_.hc, B,
                       fuse_ffn_norm ? (const float*)lw.hc_ffn_norm.ptr : nullptr, fuse_ffn_norm ? d_xn_ : nullptr, cfg_.rms_eps);
        if (prof_pf && B >= 64) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (lw.is_recr) ms_ssm += d; else ms_qsa += d;
            t0 = std::chrono::steady_clock::now();
        }

        run_hc_mix(lw, true, d_res_hc_, d_mixed_, d_hc_inj_, B, fuse_ffn_norm);
        const float* next_attn_norm = (B <= 8 && il + 1 < cfg_.n_layers && !layers_[il + 1].has_ple)
                                    ? (const float*)layers_[il + 1].hc_attn_norm.ptr : nullptr;
        run_layer_moe(il, lw, d_mixed_, d_res_hc_, d_hc_inj_, B, true, nullptr, next_attn_norm);
        if (prof_pf && B >= 64) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            ms_moe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }
    if (prof_pf && B >= 64) {
        fprintf(stderr, "[pf-prof B=%d] PLE=%.1fms SSM(30)=%.1fms QSA(10)=%.1fms MoE(40)=%.1fms\n",
                B, ms_ple, ms_ssm, ms_qsa, ms_moe);
    }

    pos_ += B;
    last_forward_B_ = B;

    if (d_h_nextn_out != nullptr) {
        HIP_CHECK(hipMemcpyAsync(d_h_nextn_out, d_res_hc_, (size_t)B * 8192 * 4, hipMemcpyDeviceToDevice, stream_));
    }

    if (!compute_logits) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        return;
    }

    int n_out = all_logits ? B : 1;
    const float* head_in = all_logits ? d_res_hc_ : (d_res_hc_ + (size_t)(B - 1) * 8192);
    int hc_dim = cfg_.hc * cfg_.n_embd;

    if (n_out <= 8 && hc_head_q6k_) {
        hip_hc_mix_fast(stream_, head_in, (const float*)d_hc_head_norm_.ptr,
                        d_hc_head_down_.ptr, d_hc_head_down_.type,
                        d_hc_head_up_.ptr, d_hc_head_up_.type, true,
                        d_xn_, d_hc_lo_, d_mixed_, d_hc_inj_,
                        cfg_.n_embd, cfg_.hc, cfg_.hc_lr, n_out, cfg_.rms_eps, false);
    } else {
        hip_hc_norm(stream_, head_in, (const float*)d_hc_head_norm_.ptr, d_xn_, cfg_.n_embd, cfg_.hc, n_out, cfg_.rms_eps);
        hip_linear(rocblas_, stream_, d_hc_head_down_.ptr, d_hc_head_down_.type, d_xn_, d_hc_lo_,
                   cfg_.hc_lr, hc_dim, n_out, d_gemm_scratch_, d_gemm_scratch_bytes_);
        hip_scale_silu(stream_, d_hc_lo_, n_out * cfg_.hc_lr, 1.0f / (float)cfg_.hc);
        hip_linear(rocblas_, stream_, d_hc_head_up_.ptr, d_hc_head_up_.type, d_hc_lo_, d_hc_gate_,
                   hc_dim, cfg_.hc_lr, n_out, d_gemm_scratch_, d_gemm_scratch_bytes_);
        hip_hc_pre_gated(stream_, d_xn_, d_hc_gate_, d_mixed_, cfg_.n_embd, cfg_.hc, n_out, hc_head_q6k_);
    }

    hip_linear(rocblas_, stream_, d_output_.ptr, d_output_.type, d_mixed_, d_logits_,
               cfg_.n_vocab, cfg_.n_embd, n_out, d_gemm_scratch_, d_gemm_scratch_bytes_);

    if (has_pen) {
        apply_penalties_device(penalties);
    }
    if (h_topk_out != nullptr) {
        hip_topk64(stream_, d_logits_, d_topk_, h_argmax_out ? d_argmax_ : nullptr, cfg_.n_vocab, n_out);
        HIP_CHECK(hipMemcpyAsync(h_topk_stage_, d_topk_, (size_t)n_out * TOPK_K * sizeof(TopKItem), hipMemcpyDeviceToHost, stream_));
        if (h_argmax_out) {
            HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, n_out * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        }
    } else if (h_argmax_out) {
        hip_argmax(stream_, d_logits_, d_argmax_, cfg_.n_vocab, n_out);
        HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, n_out * sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    }
    if (h_logits_out) {
        HIP_CHECK(hipMemcpyAsync(h_logits_out, d_logits_, (size_t)n_out * cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToHost, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    if (h_topk_out != nullptr) {
        std::memcpy(h_topk_out, h_topk_stage_, (size_t)n_out * TOPK_K * sizeof(TopKItem));
    }
    if (h_argmax_out) {
        std::memcpy(h_argmax_out, h_argmax_stage_, n_out * sizeof(int32_t));
    }
}

void RedQwenEngine::rollback_to_snapshot(int snap_idx, int new_pos) {
    if (d_rollback_table_ && n_rollback_entries_ > 0) {
        hip_rollback_snapshots(stream_, d_rollback_table_, n_rollback_entries_, snap_idx);
    } else {
        for (int il = 0; il < cfg_.n_layers; ++il) {
            auto& ls = states_[il];
            if (cfg_.is_recr[il]) {
                size_t ssm_b  = (size_t)cfg_.ssm_dt_rank * cfg_.ssm_d_state * cfg_.ssm_d_state * sizeof(float);
                size_t conv_b = (size_t)(cfg_.ssm_conv_k - 1) * 8192 * sizeof(float);
                HIP_CHECK(hipMemcpyAsync(ls.ssm_state, ls.ssm_state_snap + (size_t)snap_idx * (ssm_b / 4), ssm_b, hipMemcpyDeviceToDevice, stream_));
                HIP_CHECK(hipMemcpyAsync(ls.conv_state, ls.conv_state_snap + (size_t)snap_idx * (conv_b / 4), conv_b, hipMemcpyDeviceToDevice, stream_));
            }
            if (il == cfg_.ple_layer) {
                size_t ple_b = (size_t)9 * 8192 * sizeof(float);
                HIP_CHECK(hipMemcpyAsync(ls.ple_conv_hist, ls.ple_conv_hist_snap + (size_t)snap_idx * (ple_b / 4), ple_b, hipMemcpyDeviceToDevice, stream_));
            }
        }
    }
    pos_ = new_pos;
    if ((int)token_history_.size() > new_pos) token_history_.resize(new_pos);
}

int32_t RedQwenEngine::mtp_draft_step(int32_t token_id, const float* d_h_in, float* d_h_out,
                                      int pos_mtp, float* h_logits_out, float* out_max_prob,
                                      TopKItem* h_topk_out, const PenaltySpec* penalties) {
    // Runs blk.40 completely in VRAM using a 1-launch HIP Graph!
    compute_token_embd_host(&token_id, 1, h_embd_stage_);
    HIP_CHECK(hipMemcpyAsync(d_mtp_h_in_, d_h_in, 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));

    int pool_bucket = 0;
    if (pos_mtp >= 2048) {
        int need = (pos_mtp + 1) / 4 + 1;
        pool_bucket = 1024;
        while (pool_bucket < need) pool_bucket <<= 1;
    }
    const bool has_pen = (penalties != nullptr && penalties->n_entries > 0);
    const bool want_prob = (out_max_prob != nullptr);
    const bool topk_in_graph = (h_topk_out != nullptr && !has_pen);

    if (enable_hip_graphs_) {
        hipGraphExec_t exec = nullptr;
        for (const auto& g : mtp_graph_cache_) {
            if (g.pool_bucket == pool_bucket && g.with_prob == want_prob && g.want_topk == topk_in_graph) {
                exec = g.exec;
                break;
            }
        }
        if (exec == nullptr) {
            const auto& lw = mtp_layer_;
            int hc_dim = cfg_.hc * cfg_.n_embd;
            hipGraph_t graph = nullptr;
            HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
            HIP_CHECK(hipMemcpyAsync(d_embd_in_, h_embd_stage_, cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));
            hip_mtp_prep_eh(stream_, d_embd_in_, d_mtp_h_in_,
                            (const float*)lw.nextn_enorm.ptr, (const float*)lw.nextn_hnorm.ptr,
                            d_mtp_eh_, cfg_.n_embd, cfg_.hc, 1, cfg_.rms_eps);
            hip_linear(rocblas_, stream_, lw.nextn_eh_proj.ptr, lw.nextn_eh_proj.type, d_mtp_eh_, d_mtp_res_,
                       cfg_.n_embd, 2 * cfg_.n_embd, cfg_.hc, d_gemm_scratch_, d_gemm_scratch_bytes_);
            run_hc_mix(lw, false, d_mtp_res_, d_mixed_, d_hc_inj_, 1);
            run_layer_qsa(40, lw, mtp_state_, d_mixed_, d_block_out_, pos_mtp, d_dyn_, pool_bucket, 1);
            hip_hc_combine(stream_, d_mtp_res_, d_block_out_, nullptr, d_hc_inj_, nullptr, 0, nullptr, 0, cfg_.n_embd, cfg_.hc, 1,
                           (const float*)lw.hc_ffn_norm.ptr, d_xn_, cfg_.rms_eps);
            run_hc_mix(lw, true, d_mtp_res_, d_mixed_, d_hc_inj_, 1, true);
            run_layer_moe(40, lw, d_mixed_, d_mtp_res_, d_hc_inj_, 1, false, nullptr,
                          mtp_hc_head_q6k_ ? (const float*)lw.nextn_hc_head_norm.ptr : nullptr);
            if (mtp_hc_head_q6k_) {
                hip_hc_mix_fast(stream_, d_mtp_res_, (const float*)lw.nextn_hc_head_norm.ptr,
                                lw.nextn_hc_head_down.ptr, lw.nextn_hc_head_down.type,
                                lw.nextn_hc_head_up.ptr, lw.nextn_hc_head_up.type, true,
                                d_xn_, d_hc_lo_, d_mixed_, d_hc_inj_,
                                cfg_.n_embd, cfg_.hc, cfg_.hc_lr, 1, cfg_.rms_eps, true);
            } else {
                hip_hc_norm(stream_, d_mtp_res_, (const float*)lw.nextn_hc_head_norm.ptr, d_xn_, cfg_.n_embd, cfg_.hc, 1, cfg_.rms_eps);
                hip_linear(rocblas_, stream_, lw.nextn_hc_head_down.ptr, lw.nextn_hc_head_down.type, d_xn_, d_hc_lo_,
                           cfg_.hc_lr, hc_dim, 1, d_gemm_scratch_, d_gemm_scratch_bytes_);
                hip_scale_silu(stream_, d_hc_lo_, cfg_.hc_lr, 1.0f / (float)cfg_.hc);
                hip_linear(rocblas_, stream_, lw.nextn_hc_head_up.ptr, lw.nextn_hc_head_up.type, d_hc_lo_, d_hc_gate_,
                           hc_dim, cfg_.hc_lr, 1, d_gemm_scratch_, d_gemm_scratch_bytes_);
                hip_hc_pre_gated(stream_, d_xn_, d_hc_gate_, d_mixed_, cfg_.n_embd, cfg_.hc, 1);
            }
            hip_linear(rocblas_, stream_, d_output_.ptr, d_output_.type, d_mixed_, d_logits_,
                       cfg_.n_vocab, cfg_.n_embd, 1, d_gemm_scratch_, d_gemm_scratch_bytes_);
            if (topk_in_graph) {
                hip_topk64(stream_, d_logits_, d_topk_, d_argmax_, cfg_.n_vocab, 1);
                HIP_CHECK(hipMemcpyAsync(h_topk_stage_, d_topk_, TOPK_K * sizeof(TopKItem), hipMemcpyDeviceToHost, stream_));
                HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            } else {
                hip_argmax(stream_, d_logits_, d_argmax_, cfg_.n_vocab, 1, want_prob ? d_argmax_prob_ : nullptr);
                HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
                if (want_prob) {
                    HIP_CHECK(hipMemcpyAsync(h_argmax_prob_stage_, d_argmax_prob_, sizeof(float), hipMemcpyDeviceToHost, stream_));
                }
            }
            HIP_CHECK(hipStreamEndCapture(stream_, &graph));
            HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(graph));
            mtp_graph_cache_.push_back({pool_bucket, want_prob, topk_in_graph, exec});
        }
        h_dyn_->pos_start = pos_mtp;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        HIP_CHECK(hipGraphLaunch(exec, stream_));
        if (d_h_out) {
            HIP_CHECK(hipMemcpyAsync(d_h_out, d_mtp_res_, 8192 * 4, hipMemcpyDeviceToDevice, stream_));
        }
        if (has_pen) {
            apply_penalties_device(penalties);
            if (h_topk_out != nullptr) {
                hip_topk64(stream_, d_logits_, d_topk_, d_argmax_, cfg_.n_vocab, 1);
                HIP_CHECK(hipMemcpyAsync(h_topk_stage_, d_topk_, TOPK_K * sizeof(TopKItem), hipMemcpyDeviceToHost, stream_));
                HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            }
        }
        if (h_logits_out != nullptr) {
            HIP_CHECK(hipMemcpyAsync(h_logits_out, d_logits_, (size_t)cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToHost, stream_));
        }
        HIP_CHECK(hipStreamSynchronize(stream_));
        if (h_topk_out != nullptr) {
            std::memcpy(h_topk_out, h_topk_stage_, TOPK_K * sizeof(TopKItem));
        }
        if (out_max_prob != nullptr) *out_max_prob = h_argmax_prob_stage_[0];
        return h_argmax_stage_[0];
    }

    HIP_CHECK(hipMemcpyAsync(d_embd_in_, h_embd_stage_, cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));

    const auto& lw = mtp_layer_;
    hip_mtp_prep_eh(stream_, d_embd_in_, d_mtp_h_in_,
                    (const float*)lw.nextn_enorm.ptr, (const float*)lw.nextn_hnorm.ptr,
                    d_mtp_eh_, cfg_.n_embd, cfg_.hc, 1, cfg_.rms_eps);
    // eh_proj: [4096 -> 2048] applied to each of the 4 streams!
    hip_linear(rocblas_, stream_, lw.nextn_eh_proj.ptr, lw.nextn_eh_proj.type, d_mtp_eh_, d_mtp_res_,
               cfg_.n_embd, 2 * cfg_.n_embd, cfg_.hc, d_gemm_scratch_, d_gemm_scratch_bytes_);

    // Full QSA attention on blk.40
    run_hc_mix(lw, false, d_mtp_res_, d_mixed_, d_hc_inj_, 1);
    run_layer_qsa(40, lw, mtp_state_, d_mixed_, d_block_out_, pos_mtp, nullptr, 0, 1);
    hip_hc_combine(stream_, d_mtp_res_, d_block_out_, nullptr, d_hc_inj_, nullptr, 0, nullptr, 0, cfg_.n_embd, cfg_.hc, 1);

    // MoE on blk.40 (100% VRAM!)
    run_hc_mix(lw, true, d_mtp_res_, d_mixed_, d_hc_inj_, 1);
    run_layer_moe(40, lw, d_mixed_, d_mtp_res_, d_hc_inj_, 1, false, nullptr);

    if (d_h_out) {
        HIP_CHECK(hipMemcpyAsync(d_h_out, d_mtp_res_, 8192 * 4, hipMemcpyDeviceToDevice, stream_));
    }

    // Final MTP HC head mixer + shared output.weight
    int hc_dim = cfg_.hc * cfg_.n_embd;
    if (mtp_hc_head_q6k_) {
        hip_hc_mix_fast(stream_, d_mtp_res_, (const float*)lw.nextn_hc_head_norm.ptr,
                        lw.nextn_hc_head_down.ptr, lw.nextn_hc_head_down.type,
                        lw.nextn_hc_head_up.ptr, lw.nextn_hc_head_up.type, true,
                        d_xn_, d_hc_lo_, d_mixed_, d_hc_inj_,
                        cfg_.n_embd, cfg_.hc, cfg_.hc_lr, 1, cfg_.rms_eps, false);
    } else {
        hip_hc_norm(stream_, d_mtp_res_, (const float*)lw.nextn_hc_head_norm.ptr, d_xn_, cfg_.n_embd, cfg_.hc, 1, cfg_.rms_eps);
        hip_linear(rocblas_, stream_, lw.nextn_hc_head_down.ptr, lw.nextn_hc_head_down.type, d_xn_, d_hc_lo_,
                   cfg_.hc_lr, hc_dim, 1, d_gemm_scratch_, d_gemm_scratch_bytes_);
        hip_scale_silu(stream_, d_hc_lo_, cfg_.hc_lr, 1.0f / (float)cfg_.hc);
        hip_linear(rocblas_, stream_, lw.nextn_hc_head_up.ptr, lw.nextn_hc_head_up.type, d_hc_lo_, d_hc_gate_,
                   hc_dim, cfg_.hc_lr, 1, d_gemm_scratch_, d_gemm_scratch_bytes_);
        hip_hc_pre_gated(stream_, d_xn_, d_hc_gate_, d_mixed_, cfg_.n_embd, cfg_.hc, 1);
    }

    hip_linear(rocblas_, stream_, d_output_.ptr, d_output_.type, d_mixed_, d_logits_,
               cfg_.n_vocab, cfg_.n_embd, 1, d_gemm_scratch_, d_gemm_scratch_bytes_);
    if (has_pen) {
        apply_penalties_device(penalties);
    }
    if (h_topk_out != nullptr) {
        hip_topk64(stream_, d_logits_, d_topk_, d_argmax_, cfg_.n_vocab, 1);
        HIP_CHECK(hipMemcpyAsync(h_topk_stage_, d_topk_, TOPK_K * sizeof(TopKItem), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    } else {
        hip_argmax(stream_, d_logits_, d_argmax_, cfg_.n_vocab, 1, out_max_prob ? d_argmax_prob_ : nullptr);
        HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        if (out_max_prob != nullptr) {
            HIP_CHECK(hipMemcpyAsync(h_argmax_prob_stage_, d_argmax_prob_, sizeof(float), hipMemcpyDeviceToHost, stream_));
        }
    }
    if (h_logits_out != nullptr) {
        HIP_CHECK(hipMemcpyAsync(h_logits_out, d_logits_, (size_t)cfg_.n_vocab * sizeof(float), hipMemcpyDeviceToHost, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    if (h_topk_out != nullptr) {
        std::memcpy(h_topk_out, h_topk_stage_, TOPK_K * sizeof(TopKItem));
    }
    if (out_max_prob != nullptr) *out_max_prob = h_argmax_prob_stage_[0];
    return h_argmax_stage_[0];
}

void RedQwenEngine::mtp_feed_accepted(const int32_t* next_tokens, const float* d_h_trunk,
                                      int pos_start, int count,
                                      float* d_h_last_out, int32_t* next_draft_tok_out) {
    if (count <= 0) return;
    if (count > 8) {
        for (int off = 0; off < count; off += 8) {
            int c = std::min(8, count - off);
            bool last = (off + c == count);
            mtp_feed_accepted(next_tokens + off, d_h_trunk + (size_t)off * 8192,
                              pos_start + off, c,
                              last ? d_h_last_out : nullptr,
                              last ? next_draft_tok_out : nullptr);
        }
        return;
    }
    compute_token_embd_host(next_tokens, count, h_embd_stage_);
    HIP_CHECK(hipMemcpyAsync(d_embd_in_, h_embd_stage_, (size_t)count * cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));

    const auto& lw = mtp_layer_;
    hip_mtp_prep_eh(stream_, d_embd_in_, d_h_trunk,
                    (const float*)lw.nextn_enorm.ptr, (const float*)lw.nextn_hnorm.ptr,
                    d_mtp_eh_, cfg_.n_embd, cfg_.hc, count, cfg_.rms_eps);
    hip_linear(rocblas_, stream_, lw.nextn_eh_proj.ptr, lw.nextn_eh_proj.type, d_mtp_eh_, d_mtp_res_,
               cfg_.n_embd, 2 * cfg_.n_embd, count * cfg_.hc, d_gemm_scratch_, d_gemm_scratch_bytes_);

    run_hc_mix(lw, false, d_mtp_res_, d_mixed_, d_hc_inj_, count);

    if (d_h_last_out == nullptr && next_draft_tok_out == nullptr) {
        // KV + Indexer cache sync ONLY: group idx_k + attn_k + attn_v into 1 launch!
        LinearGroupItem kv_in[3] = {
            { lw.idx_k_proj.ptr, lw.idx_k_proj.type, d_idx_k_, cfg_.idx_head_dim              },
            { lw.attn_k.ptr,     lw.attn_k.type,     d_qsa_k_, cfg_.n_head_kv * cfg_.head_dim },
            { lw.attn_v.ptr,     lw.attn_v.type,     d_qsa_v_, cfg_.n_head_kv * cfg_.head_dim },
        };
        hip_linear_grouped(rocblas_, stream_, d_mixed_, cfg_.n_embd, count, kv_in, 3, d_gemm_scratch_, d_gemm_scratch_bytes_);
        hip_qsa_indexer_prep(stream_, d_idx_k_, d_idx_q_raw_,
                             (const float*)lw.idx_k_norm.ptr, (const float*)lw.idx_q_norm.ptr,
                             mtp_state_.idx_k_raw, mtp_state_.idx_k_pool, d_idx_q_,
                             pos_start, nullptr, count, cfg_.rms_eps, cfg_.rope_theta);
        hip_qsa_qkv_prep(stream_, d_qsa_qfull_, d_qsa_k_, d_qsa_v_,
                         (const float*)lw.attn_q_norm.ptr, (const float*)lw.attn_k_norm.ptr,
                         d_qsa_q_, d_qsa_gate_, mtp_state_.k_cache, mtp_state_.v_cache, opts_.kv_cache_type,
                         pos_start, nullptr, count, cfg_.rms_eps, cfg_.rope_theta);
        HIP_CHECK(hipStreamSynchronize(stream_));
        return;
    }

    run_layer_qsa(40, lw, mtp_state_, d_mixed_, d_block_out_, pos_start, nullptr, 0, count);
    hip_hc_combine(stream_, d_mtp_res_, d_block_out_, nullptr, d_hc_inj_, nullptr, 0, nullptr, 0, cfg_.n_embd, cfg_.hc, count);

    run_hc_mix(lw, true, d_mtp_res_, d_mixed_, d_hc_inj_, count);
    run_layer_moe(40, lw, d_mixed_, d_mtp_res_, d_hc_inj_, count, false, nullptr);

    const float* last_res = d_mtp_res_ + (size_t)(count - 1) * 8192;
    if (d_h_last_out) {
        HIP_CHECK(hipMemcpyAsync(d_h_last_out, last_res, 8192 * 4, hipMemcpyDeviceToDevice, stream_));
    }

    if (next_draft_tok_out) {
        int hc_dim = cfg_.hc * cfg_.n_embd;
        if (mtp_hc_head_q6k_) {
            hip_hc_mix_fast(stream_, last_res, (const float*)lw.nextn_hc_head_norm.ptr,
                            lw.nextn_hc_head_down.ptr, lw.nextn_hc_head_down.type,
                            lw.nextn_hc_head_up.ptr, lw.nextn_hc_head_up.type, true,
                            d_xn_, d_hc_lo_, d_mixed_, d_hc_inj_,
                            cfg_.n_embd, cfg_.hc, cfg_.hc_lr, 1, cfg_.rms_eps, false);
        } else {
            hip_hc_norm(stream_, last_res, (const float*)lw.nextn_hc_head_norm.ptr, d_xn_, cfg_.n_embd, cfg_.hc, 1, cfg_.rms_eps);
            hip_linear(rocblas_, stream_, lw.nextn_hc_head_down.ptr, lw.nextn_hc_head_down.type, d_xn_, d_hc_lo_,
                       cfg_.hc_lr, hc_dim, 1, d_gemm_scratch_, d_gemm_scratch_bytes_);
            hip_scale_silu(stream_, d_hc_lo_, cfg_.hc_lr, 1.0f / (float)cfg_.hc);
            hip_linear(rocblas_, stream_, lw.nextn_hc_head_up.ptr, lw.nextn_hc_head_up.type, d_hc_lo_, d_hc_gate_,
                       hc_dim, cfg_.hc_lr, 1, d_gemm_scratch_, d_gemm_scratch_bytes_);
            hip_hc_pre_gated(stream_, d_xn_, d_hc_gate_, d_mixed_, cfg_.n_embd, cfg_.hc, 1);
        }

        hip_linear(rocblas_, stream_, d_output_.ptr, d_output_.type, d_mixed_, d_logits_,
                   cfg_.n_vocab, cfg_.n_embd, 1, d_gemm_scratch_, d_gemm_scratch_bytes_);
        hip_argmax(stream_, d_logits_, d_argmax_, cfg_.n_vocab, 1);
        HIP_CHECK(hipMemcpyAsync(h_argmax_stage_, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        *next_draft_tok_out = h_argmax_stage_[0];
    } else {
        HIP_CHECK(hipStreamSynchronize(stream_));
    }
}

void RedQwenEngine::mtp_feed_from_res_hc(const int32_t* next_tokens, int pos_start, int count) {
    if (!has_mtp_ || count <= 0) return;
    if (enable_hip_graphs_ && count >= 1 && count <= 8) {
        // Fast 1-launch ZERO-SYNC HIP Graph path for MTP KV+Indexer sync!
        compute_token_embd_host(next_tokens, count, h_mtp_feed_embd_);
        hipGraphExec_t exec = nullptr;
        for (const auto& g : mtp_feed_graph_cache_) {
            if (g.count == count) { exec = g.exec; break; }
        }
        if (exec == nullptr) {
            const auto& lw = mtp_layer_;
            hipGraph_t graph = nullptr;
            HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
            HIP_CHECK(hipMemcpyAsync(d_embd_in_, h_mtp_feed_embd_, (size_t)count * cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));
            hip_mtp_prep_eh(stream_, d_embd_in_, d_res_hc_,
                            (const float*)lw.nextn_enorm.ptr, (const float*)lw.nextn_hnorm.ptr,
                            d_mtp_eh_, cfg_.n_embd, cfg_.hc, count, cfg_.rms_eps);
            hip_linear(rocblas_, stream_, lw.nextn_eh_proj.ptr, lw.nextn_eh_proj.type, d_mtp_eh_, d_mtp_res_,
                       cfg_.n_embd, 2 * cfg_.n_embd, count * cfg_.hc, d_gemm_scratch_, d_gemm_scratch_bytes_);
            run_hc_mix(lw, false, d_mtp_res_, d_mixed_, d_hc_inj_, count);
            LinearGroupItem kv_in[3] = {
                { lw.idx_k_proj.ptr, lw.idx_k_proj.type, d_idx_k_, cfg_.idx_head_dim              },
                { lw.attn_k.ptr,     lw.attn_k.type,     d_qsa_k_, cfg_.n_head_kv * cfg_.head_dim },
                { lw.attn_v.ptr,     lw.attn_v.type,     d_qsa_v_, cfg_.n_head_kv * cfg_.head_dim },
            };
            hip_linear_grouped(rocblas_, stream_, d_mixed_, cfg_.n_embd, count, kv_in, 3, d_gemm_scratch_, d_gemm_scratch_bytes_);
            hip_qsa_indexer_prep(stream_, d_idx_k_, d_idx_q_raw_,
                                 (const float*)lw.idx_k_norm.ptr, (const float*)lw.idx_q_norm.ptr,
                                 mtp_state_.idx_k_raw, mtp_state_.idx_k_pool, d_idx_q_,
                                 pos_start, d_dyn_feed_, count, cfg_.rms_eps, cfg_.rope_theta);
            hip_qsa_qkv_prep(stream_, d_qsa_qfull_, d_qsa_k_, d_qsa_v_,
                             (const float*)lw.attn_q_norm.ptr, (const float*)lw.attn_k_norm.ptr,
                             d_qsa_q_, d_qsa_gate_, mtp_state_.k_cache, mtp_state_.v_cache, opts_.kv_cache_type,
                             pos_start, d_dyn_feed_, count, cfg_.rms_eps, cfg_.rope_theta);
            HIP_CHECK(hipStreamEndCapture(stream_, &graph));
            HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(graph));
            mtp_feed_graph_cache_.push_back({count, exec});
        }
        h_dyn_feed_->pos_start = pos_start;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        HIP_CHECK(hipGraphLaunch(exec, stream_));
        return;
    }
    mtp_feed_accepted(next_tokens, d_res_hc_, pos_start, count, nullptr, nullptr);
}

void RedQwenEngine::copy_res_hc(float* d_dst, int idx, bool sync) {
    if (!d_dst || last_forward_B_ <= 0) return;
    int i = (idx < 0) ? (last_forward_B_ - 1) : idx;
    if (i < 0) i = 0;
    if (i >= last_forward_B_) i = last_forward_B_ - 1;
    HIP_CHECK(hipMemcpyAsync(d_dst, d_res_hc_ + (size_t)i * 8192, 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
    if (sync) HIP_CHECK(hipStreamSynchronize(stream_));
}

void RedQwenEngine::reset_expert_stats() {
    if (h_exp_hits_) std::memset(h_exp_hits_, 0, (size_t)cfg_.n_layers * cfg_.n_experts * sizeof(uint32_t));
}

void RedQwenEngine::decay_expert_stats(float factor) {
    if (!h_exp_hits_) return;
    const size_t n = (size_t)cfg_.n_layers * cfg_.n_experts;
    for (size_t i = 0; i < n; ++i) {
        h_exp_hits_[i] = (uint32_t)((float)h_exp_hits_[i] * factor);
    }
}

double RedQwenEngine::get_vram_hit_rate() const {
    if (!h_exp_hits_) return 0.0;
    uint64_t vram_hits = 0, total_hits = 0;
    for (int il = 0; il < cfg_.n_layers; ++il) {
        for (int e = 0; e < cfg_.n_experts; ++e) {
            uint32_t h = h_exp_hits_[(size_t)il * cfg_.n_experts + e];
            total_hits += h;
            if (layers_[il].h_exps[e].is_vram) vram_hits += h;
        }
    }
    return total_hits > 0 ? (double)vram_hits / (double)total_hits : 0.0;
}

int RedQwenEngine::promote_hot_experts(int max_swaps) {
    if (all_experts_in_vram_) return 0;
    // Swap hottest RAM experts with coldest same-size VRAM experts using pinned staging buffer!
    int total_swaps = 0;

    for (int il = 0; il < cfg_.n_layers && total_swaps < max_swaps; ++il) {
        auto& lw = layers_[il];
        size_t exp_bytes = lw.exp_gu_bytes * 2 + lw.exp_down_bytes;
        if (h_swap_stage_bytes_ < exp_bytes) {
            if (h_swap_stage_) (void)hipHostFree(h_swap_stage_);
            h_swap_stage_bytes_ = (exp_bytes + 4095) & ~4095ULL;
            HIP_CHECK(hipHostMalloc(&h_swap_stage_, h_swap_stage_bytes_, hipHostMallocDefault));
        }

        std::vector<std::pair<uint32_t, int>> vram_list, ram_list;
        for (int e = 0; e < cfg_.n_experts; ++e) {
            uint32_t h = h_exp_hits_[(size_t)il * cfg_.n_experts + e];
            if (lw.h_exps[e].is_vram) vram_list.push_back({h, e});
            else ram_list.push_back({h, e});
        }
        if (vram_list.empty() || ram_list.empty()) continue;

        std::sort(vram_list.begin(), vram_list.end()); // ascending (coldest first)
        std::sort(ram_list.begin(), ram_list.end(), std::greater<>()); // descending (hottest first)

        bool changed = false;
        size_t n_check = std::min(vram_list.size(), ram_list.size());
        for (size_t i = 0; i < n_check && total_swaps < max_swaps; ++i) {
            if (ram_list[i].first <= vram_list[i].first + 1) break; // require meaningful gain
            int e_hot  = ram_list[i].second;
            int e_cold = vram_list[i].second;

            void* vram_ptr = const_cast<void*>(lw.h_exps[e_cold].gate_ptr);
            void* ram_ptr  = const_cast<void*>(lw.h_exps[e_hot].gate_ptr);
            // Swap contents using pinned staging buffer (full PCIe 5.0 DMA!)
            HIP_CHECK(hipMemcpyAsync(h_swap_stage_, vram_ptr, exp_bytes, hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipMemcpyAsync(vram_ptr, ram_ptr, exp_bytes, hipMemcpyHostToDevice, stream_));
            HIP_CHECK(hipStreamSynchronize(stream_));
            std::memcpy(ram_ptr, h_swap_stage_, exp_bytes);

            // Compute zero-copy device pointer for ram_ptr
            size_t ram_off = (const uint8_t*)ram_ptr - (const uint8_t*)h_moe_pinned_pool_;
            uint8_t* zc_ptr = (uint8_t*)d_moe_zc_pool_ + ram_off;

            // Update h_exps
            lw.h_exps[e_hot].gate_ptr  = (uint8_t*)vram_ptr;
            lw.h_exps[e_hot].up_ptr    = (uint8_t*)vram_ptr + lw.exp_gu_bytes;
            lw.h_exps[e_hot].down_ptr  = (uint8_t*)vram_ptr + lw.exp_gu_bytes * 2;
            lw.h_exps[e_hot].is_vram   = 1;

            lw.h_exps[e_cold].gate_ptr = (uint8_t*)ram_ptr;
            lw.h_exps[e_cold].up_ptr   = (uint8_t*)ram_ptr + lw.exp_gu_bytes;
            lw.h_exps[e_cold].down_ptr = (uint8_t*)ram_ptr + lw.exp_gu_bytes * 2;
            lw.h_exps[e_cold].is_vram  = 0;

            changed = true;
            ++total_swaps;
            (void)zc_ptr;
        }

        if (changed) {
            // Re-upload d_exps for this layer with correct device/ZC pointers
            std::vector<ExpertDesc> d_desc(cfg_.n_experts);
            for (int e = 0; e < cfg_.n_experts; ++e) {
                d_desc[e] = lw.h_exps[e];
                if (!d_desc[e].is_vram) {
                    size_t off = (const uint8_t*)lw.h_exps[e].gate_ptr - (const uint8_t*)h_moe_pinned_pool_;
                    uint8_t* zp = (uint8_t*)d_moe_zc_pool_ + off;
                    d_desc[e].gate_ptr = zp;
                    d_desc[e].up_ptr   = zp + lw.exp_gu_bytes;
                    d_desc[e].down_ptr = zp + lw.exp_gu_bytes * 2;
                }
            }
            HIP_CHECK(hipMemcpy(lw.d_exps, d_desc.data(), sizeof(ExpertDesc) * cfg_.n_experts, hipMemcpyHostToDevice));
        }
    }
    return total_swaps;
}

bool RedQwenEngine::save_expert_stats(const std::string& path) const {
    if (!h_exp_hits_) return false;
    std::ofstream fout(path);
    if (!fout) return false;
    for (int il = 0; il < cfg_.n_layers; ++il) {
        for (int e = 0; e < cfg_.n_experts; ++e) {
            fout << il << " " << e << " " << h_exp_hits_[(size_t)il * cfg_.n_experts + e] << "\n";
        }
    }
    return true;
}

void RedQwenEngine::profile_single_token(int32_t tok, int B) {
    if (B < 1) B = 1;
    if (B > 4) B = 4;
    auto t_ms = []() {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    enum ProfCat {
        PC_EMBD_H2D = 0, PC_PLE, PC_HC_ATTN,
        PC_SSM_IN, PC_SSM_PREP, PC_SSM_GDN, PC_SSM_OUT,
        PC_QSA_IN, PC_QSA_IDX, PC_QSA_PREP, PC_QSA_ATTN, PC_QSA_OUT,
        PC_HC_COMB_A, PC_HC_FFN,
        PC_ROUTER, PC_MOE_DISP, PC_MOE_GPU, PC_SHEXP, PC_HC_COMB_F,
        PC_HEAD_HC, PC_HEAD_LM, PC_HEAD_SAMP,
        PC_COUNT
    };
    static const char* kCatNames[PC_COUNT] = {
        "embd_h2d", "ple", "hc_attn",
        "ssm_in", "ssm_prep", "ssm_gdn", "ssm_out",
        "qsa_in", "qsa_idx", "qsa_prep", "qsa_attn", "qsa_out",
        "hc_comb_a", "hc_ffn",
        "router", "moe_disp", "moe_gpu", "shexp", "hc_comb_f",
        "head_hc", "head_lm", "head_samp"
    };

    // Pre-allocate HIP events for zero-sync GPU-side profiling (~600 events)
    std::vector<hipEvent_t> evs;
    std::vector<int> ev_cat;
    evs.reserve(700);
    ev_cat.reserve(700);
    auto make_ev = [&]() -> hipEvent_t {
        hipEvent_t e;
        HIP_CHECK(hipEventCreate(&e));
        evs.push_back(e);
        return e;
    };
    auto mark = [&](int cat) {
        hipEvent_t e = make_ev();
        HIP_CHECK(hipEventRecord(e, stream_));
        ev_cat.push_back(cat);
    };

    int32_t toks[4];
    for (int i = 0; i < B; ++i) toks[i] = tok + i;
    int pos_start = pos_;
    if (pos_start + B > max_ctx_) pos_start = 16;
    if ((int)token_history_.size() < pos_start + B) token_history_.resize(pos_start + B);
    for (int i = 0; i < B; ++i) token_history_[pos_start + i] = toks[i];

    double th0 = t_ms();
    compute_token_embd_host(toks, B, h_embd_stage_);
    compute_ple_embd_host(toks, B, pos_start, h_ple_stage_);
    double host_embd_ms = t_ms() - th0;

    const bool save_snap = (B > 1 && has_mtp_);
    const bool all_logits = (B > 1);
    const int  n_out = all_logits ? B : 1;

    // Initial timestamp before any GPU work
    hipEvent_t ev_start = make_ev();
    HIP_CHECK(hipEventRecord(ev_start, stream_));

    HIP_CHECK(hipMemcpyAsync(d_embd_in_, h_embd_stage_, (size_t)B * cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));
    if (cfg_.ple_layer >= 0) {
        HIP_CHECK(hipMemcpyAsync(d_ple_embd_, h_ple_stage_, (size_t)B * cfg_.n_embd * 4, hipMemcpyHostToDevice, stream_));
    }
    hip_hc_init(stream_, d_embd_in_, d_res_hc_, cfg_.n_embd, cfg_.hc, B);
    mark(PC_EMBD_H2D);

    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& lw = layers_[il];
        auto& ls = states_[il];
        if (lw.has_ple) {
            LinearGroupItem ple_in[2] = {
                { lw.ple_key.ptr,   lw.ple_key.type,   d_ple_key_, cfg_.hc * cfg_.n_embd },
                { lw.ple_value.ptr, lw.ple_value.type, d_ple_val_, cfg_.n_embd           },
            };
            hip_linear_grouped(rocblas_, stream_, d_ple_embd_, cfg_.n_embd, B, ple_in, 2, d_gemm_scratch_, d_gemm_scratch_bytes_);
            hip_ple_apply(stream_, d_res_hc_, d_ple_key_, d_ple_val_,
                          (const float*)lw.ple_norm_key.ptr, (const float*)lw.ple_norm_query.ptr,
                          (const float*)lw.ple_norm_conv.ptr, lw.ple_conv1d.ptr, lw.ple_conv1d.type,
                          ls.ple_conv_hist, save_snap ? ls.ple_conv_hist_snap : nullptr,
                          cfg_.n_embd, cfg_.hc, B, cfg_.rms_eps);
            mark(PC_PLE);
        }

        bool attn_pre_normed = (il > 0 && !lw.has_ple);
        run_hc_mix(lw, false, d_res_hc_, d_mixed_, d_hc_inj_, B, attn_pre_normed);
        mark(PC_HC_ATTN);

        if (lw.is_recr) {
            LinearGroupItem ssm_in[2] = {
                { lw.attn_qkv_gate.ptr,  lw.attn_qkv_gate.type,  d_qkvz_, 12288 },
                { lw.ssm_beta_alpha.ptr, lw.ssm_beta_alpha.type, d_ba_,   64    },
            };
            hip_linear_grouped(rocblas_, stream_, d_mixed_, cfg_.n_embd, B, ssm_in, 2, d_gemm_scratch_, d_gemm_scratch_bytes_);
            mark(PC_SSM_IN);

            hip_ssm_prep(stream_, d_qkvz_, d_ba_, (const float*)lw.ssm_conv1d.ptr,
                         (const float*)lw.ssm_dt_bias.ptr, (const float*)lw.ssm_a.ptr,
                         ls.conv_state, save_snap ? ls.conv_state_snap : nullptr,
                         d_ssm_q_, d_ssm_k_, d_ssm_v_, d_ssm_g_, d_ssm_beta_, B, cfg_.rms_eps);
            mark(PC_SSM_PREP);

            bool fuse_q8 = (lw.ssm_out.type != GGMLType::BF16 && lw.ssm_out.type != GGMLType::F32);
            hip_gdn_and_norm(stream_, d_ssm_q_, d_ssm_k_, d_ssm_v_, d_ssm_g_, d_ssm_beta_,
                             d_qkvz_, (const float*)lw.ssm_norm.ptr,
                             ls.ssm_state, save_snap ? ls.ssm_state_snap : nullptr,
                             d_ssm_normed_, B, cfg_.rms_eps, fuse_q8);
            mark(PC_SSM_GDN);

            if (fuse_q8) hip_linear_prequant(stream_, lw.ssm_out.ptr, lw.ssm_out.type, d_block_out_, cfg_.n_embd, 4096, B);
            else         hip_linear(rocblas_, stream_, lw.ssm_out.ptr, lw.ssm_out.type, d_ssm_normed_, d_block_out_, cfg_.n_embd, 4096, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
            mark(PC_SSM_OUT);
        } else {
            LinearGroupItem qsa_in[5] = {
                { lw.attn_q.ptr,     lw.attn_q.type,     d_qsa_qfull_, cfg_.n_head * cfg_.head_dim * 2     },
                { lw.idx_k_proj.ptr, lw.idx_k_proj.type, d_idx_k_,     cfg_.idx_head_dim                   },
                { lw.idx_q_proj.ptr, lw.idx_q_proj.type, d_idx_q_raw_, cfg_.idx_n_head * cfg_.idx_head_dim },
                { lw.attn_k.ptr,     lw.attn_k.type,     d_qsa_k_,     cfg_.n_head_kv * cfg_.head_dim      },
                { lw.attn_v.ptr,     lw.attn_v.type,     d_qsa_v_,     cfg_.n_head_kv * cfg_.head_dim      },
            };
            hip_linear_grouped(rocblas_, stream_, d_mixed_, cfg_.n_embd, B, qsa_in, 5, d_gemm_scratch_, d_gemm_scratch_bytes_);
            mark(PC_QSA_IN);

            hip_qsa_indexer_prep(stream_, d_idx_k_, d_idx_q_raw_,
                                 (const float*)lw.idx_k_norm.ptr, (const float*)lw.idx_q_norm.ptr,
                                 ls.idx_k_raw, ls.idx_k_pool, d_idx_q_,
                                 pos_start, nullptr, B, cfg_.rms_eps, cfg_.rope_theta);
            hip_qsa_indexer_topk(stream_, d_idx_q_, ls.idx_k_pool, d_idx_scores_, d_idx_topk_,
                                 pos_start, nullptr, 0, B);
            mark(PC_QSA_IDX);

            hip_qsa_qkv_prep(stream_, d_qsa_qfull_, d_qsa_k_, d_qsa_v_,
                             (const float*)lw.attn_q_norm.ptr, (const float*)lw.attn_k_norm.ptr,
                             d_qsa_q_, d_qsa_gate_, ls.k_cache, ls.v_cache, opts_.kv_cache_type,
                             pos_start, nullptr, B, cfg_.rms_eps, cfg_.rope_theta);
            mark(PC_QSA_PREP);

            float kq_scale = 1.0f / std::sqrt((float)cfg_.head_dim);
            bool fuse_q8 = (lw.attn_output.type != GGMLType::BF16 && lw.attn_output.type != GGMLType::F32);
            hip_qsa_flash_attn(stream_, d_qsa_q_, d_qsa_gate_, ls.k_cache, ls.v_cache, opts_.kv_cache_type,
                               d_idx_topk_, d_qsa_out_, d_qsa_partial_, pos_start, nullptr, B, kq_scale, fuse_q8);
            mark(PC_QSA_ATTN);

            if (fuse_q8) hip_linear_prequant(stream_, lw.attn_output.ptr, lw.attn_output.type, d_block_out_, cfg_.n_embd, cfg_.n_head * cfg_.head_dim, B);
            else         hip_linear(rocblas_, stream_, lw.attn_output.ptr, lw.attn_output.type, d_qsa_out_, d_block_out_, cfg_.n_embd, cfg_.n_head * cfg_.head_dim, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
            mark(PC_QSA_OUT);
        }

        hip_hc_combine(stream_, d_res_hc_, d_block_out_, nullptr, d_hc_inj_, nullptr, 0, nullptr, 0, cfg_.n_embd, cfg_.hc, B,
                       (const float*)lw.hc_ffn_norm.ptr, d_xn_, cfg_.rms_eps);
        mark(PC_HC_COMB_A);

        run_hc_mix(lw, true, d_res_hc_, d_mixed_, d_hc_inj_, B, true);
        mark(PC_HC_FFN);

        hip_linear(rocblas_, stream_, lw.ffn_gate_inp.ptr, lw.ffn_gate_inp.type, d_mixed_, d_router_logits_,
                   cfg_.n_experts, cfg_.n_embd, B, d_gemm_scratch_, d_gemm_scratch_bytes_);
        mark(PC_ROUTER);

        bool use_mb = opts_.enable_hybrid_cpu && !all_experts_in_vram_ && (opts_.cpu_ram_share > 0.0f);
        uint32_t step = use_mb ? (++mailbox_step_) : 0;
        hip_moe_route_and_dispatch(stream_, d_router_logits_, d_mixed_, lw.d_exps,
                                   d_gpu_moe_list_, d_moe_out_, use_mb ? d_mailbox_ : nullptr,
                                   step, nullptr, 0, il, B, cfg_.n_embd,
                                   use_mb ? opts_.cpu_ram_share : 0.0f, nullptr);
        mark(PC_MOE_DISP);

        bool x_q8_ready = (lw.ffn_gate_inp.type == GGMLType::Q8_0 && cfg_.n_experts >= 256);
        hip_moe_gpu_exec(stream_, d_mixed_, lw.d_exps, d_gpu_moe_list_,
                         d_moe_h_, d_moe_out_, B, cfg_.n_embd, cfg_.n_ff_exp, x_q8_ready);
        mark(PC_MOE_GPU);

        hip_shexp_fused(stream_, d_mixed_,
                        lw.ffn_gate_shexp.ptr, lw.ffn_gate_shexp.type,
                        lw.ffn_up_shexp.ptr,   lw.ffn_up_shexp.type,
                        lw.ffn_down_shexp.ptr, lw.ffn_down_shexp.type,
                        (const float*)lw.ffn_gate_inp_shexp.ptr,
                        d_shexp_h_, d_shexp_gate_, d_shexp_out_,
                        cfg_.n_embd, cfg_.n_ff_shexp, B);
        mark(PC_SHEXP);

        const bool fuse_head_norm = (il + 1 == cfg_.n_layers && (all_logits || B == 1) && hc_head_q6k_);
        const float* next_attn_norm = (il + 1 < cfg_.n_layers && !layers_[il + 1].has_ple)
                                    ? (const float*)layers_[il + 1].hc_attn_norm.ptr
                                    : (fuse_head_norm ? (const float*)d_hc_head_norm_.ptr : nullptr);
        hip_hc_combine(stream_, d_res_hc_, d_moe_out_, d_shexp_out_, d_hc_inj_,
                       use_mb ? d_mailbox_ : nullptr, step, nullptr, 0, cfg_.n_embd, cfg_.hc, B,
                       next_attn_norm, next_attn_norm ? d_xn_ : nullptr, cfg_.rms_eps,
                       use_mb ? &d_gpu_moe_list_->skip_step : nullptr);
        mark(PC_HC_COMB_F);
    }
    pos_ = pos_start + B;

    const float* head_in = all_logits ? d_res_hc_ : (d_res_hc_ + (size_t)(B - 1) * 8192);
    if (hc_head_q6k_) {
        hip_hc_mix_fast(stream_, head_in, (const float*)d_hc_head_norm_.ptr,
                        d_hc_head_down_.ptr, d_hc_head_down_.type,
                        d_hc_head_up_.ptr, d_hc_head_up_.type, true,
                        d_xn_, d_hc_lo_, d_mixed_, d_hc_inj_,
                        cfg_.n_embd, cfg_.hc, cfg_.hc_lr, n_out, cfg_.rms_eps, true);
    }
    mark(PC_HEAD_HC);

    hip_linear(rocblas_, stream_, d_output_.ptr, d_output_.type, d_mixed_, d_logits_,
               cfg_.n_vocab, cfg_.n_embd, n_out, d_gemm_scratch_, d_gemm_scratch_bytes_);
    mark(PC_HEAD_LM);

    hip_argmax(stream_, d_logits_, d_argmax_, cfg_.n_vocab, n_out);
    mark(PC_HEAD_SAMP);

    HIP_CHECK(hipStreamSynchronize(stream_));

    double acc[PC_COUNT] = {};
    int    cnt[PC_COUNT] = {};
    for (size_t i = 0; i < ev_cat.size(); ++i) {
        float dt = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&dt, evs[i], evs[i + 1]));
        acc[ev_cat[i]] += (double)dt;
        cnt[ev_cat[i]] += 1;
    }
    float total_gpu_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&total_gpu_ms, evs.front(), evs.back()));
    for (auto e : evs) (void)hipEventDestroy(e);

    printf("\n[HIP Event Profile B=%d snap=%d share=%.2f] GPU=%.3f ms (%.1f tok/s eq) | Host embd/PLE=%.3f ms\n",
           B, (int)save_snap, opts_.cpu_ram_share, total_gpu_ms,
           (total_gpu_ms > 0.0f ? 1000.0 / total_gpu_ms : 0.0), host_embd_ms);
    for (int c = 0; c < PC_COUNT; ++c) {
        if (cnt[c] == 0) continue;
        printf("  %-12s : %6.3f ms (%5.1f%%)  [%2dx, %5.1f us/call]\n",
               kCatNames[c], acc[c], 100.0 * acc[c] / total_gpu_ms, cnt[c], acc[c] * 1000.0 / cnt[c]);
    }
}

} // namespace rq
