#pragma once

#include "model.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rq {

struct GenerationRequest {
    std::vector<int32_t> prompt_tokens;
    int max_tokens = 2048;
    SamplingParams sampling;
    std::vector<std::string> stop_strings;
    bool use_mtp = true;
    bool parse_thinking = false;
    bool start_in_thinking = false;
    int  reasoning_budget = -1; // < 0: unlimited, 0: off, > 0: max thinking tokens before forced </think>
    std::string reasoning_budget_message = "\n\nOK, I have enough to answer now.\n";
    // Streaming delta callback: return false to abort generation early
    std::function<bool(const std::string& content_delta, const std::string& reasoning_delta)> on_delta;
};

struct GenerationResult {
    std::string content;
    std::string reasoning_content;
    std::string finish_reason = "stop"; // "stop", "length", "abort"
    std::vector<int32_t> generated_tokens; // exact non-stop token IDs emitted in this generation
    int    prompt_tokens = 0;
    int    cached_prompt_tokens = 0;
    int    completion_tokens = 0;
    int    thinking_tokens = 0;
    bool   thinking_budget_hit = false;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int    mtp_drafted = 0;
    int    mtp_accepted = 0;
};

class Generator {
public:
    Generator(RedQwenEngine& engine, const Qwen4Tokenizer& tokenizer);
    ~Generator();

    GenerationResult generate(const GenerationRequest& req);

    // Optional automatic hot-expert promotion between requests
    void set_auto_promote(bool enable, int min_tokens = 128, const std::string& save_path = "");
    void maybe_promote_hot_experts();
    void invalidate_cache();

private:
    RedQwenEngine&        engine_;
    const Qwen4Tokenizer& tokenizer_;
    Sampler               sampler_;

    // Device staging buffers for MTP hidden states
    float* d_h_trunk_ = nullptr; // [8, 8192]
    float* d_h_last_  = nullptr; // [8192]
    float* d_h_cur_   = nullptr; // [8192]
    float* d_h_next_  = nullptr; // [8192]
    int    mtp_pos_   = 0;
    bool   mtp_synced_ = false;

    // Host staging buffers for GPU top-64 sampling (used only when temperature > 0 or penalties active)
    std::vector<TopKItem> h_topk_single_;
    std::vector<TopKItem> h_topk_batch_;
    std::vector<TopKItem> h_topk_draft_;

    // Auto hot-expert promotion state (continuous EMA tracking!)
    bool        auto_promote_ = false;
    int         auto_promote_min_tokens_ = 128;
    int         total_generated_tokens_ = 0;
    int         tokens_since_promote_ = 0;
    std::string hot_experts_save_path_;
};

} // namespace rq
