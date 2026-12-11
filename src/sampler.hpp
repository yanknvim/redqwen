#pragma once

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace rq {

struct TopKItem;

struct SamplingParams {
    float temperature       = 0.7f;  // <= 0.0f means greedy argmax
    int   top_k             = 20;    // <= 0 disables top_k
    float top_p             = 0.95f; // >= 1.0f disables top_p
    float min_p             = 0.0f;  // <= 0.0f disables min_p
    float repeat_penalty    = 1.0f;  // 1.0f disables
    int   repeat_last_n     = 64;
    float presence_penalty  = 0.0f;
    float frequency_penalty = 0.0f;
    uint64_t seed           = 0;     // 0 = random_device
};

struct SparseDist {
    std::vector<std::pair<int32_t, float>> items; // (token_id, prob), sums to 1.0

    float prob_of(int32_t tok) const {
        for (const auto& kv : items) {
            if (kv.first == tok) return kv.second;
        }
        return 0.0f;
    }
};

class Sampler {
public:
    explicit Sampler(uint64_t seed = 0);
    void reseed(uint64_t seed);

    // Build sparse filtered probability distribution (after penalties, temp, top_k, min_p, top_p).
    void build_dist(const float* logits, int vocab_size,
                    const SamplingParams& params,
                    const int32_t* history, int hist_len,
                    SparseDist& out_dist);

    // Build sparse filtered distribution from GPU-extracted descending top-K items (penalties already applied on GPU).
    void build_dist_from_topk(const TopKItem* items, int n_items,
                              const SamplingParams& params,
                              SparseDist& out_dist);

    // Sample a single token from a SparseDist
    int32_t sample_from_dist(const SparseDist& dist);

    // Sample a single token from GPU-extracted top-K items
    int32_t sample_from_topk(const TopKItem* items, int n_items,
                             const SamplingParams& params);

    // Convenience: build_dist + sample_from_dist (fast greedy path if temperature <= 0)
    int32_t sample(const float* logits, int vocab_size,
                   const SamplingParams& params,
                   const int32_t* history = nullptr, int hist_len = 0);

    // Exact lossless Leviathan et al. speculative verification step:
    // Given target distribution `p` and draft distribution `q` + drafted token `draft_tok`,
    // returns true if `draft_tok` is accepted; otherwise returns false and writes the
    // corrected residual token from norm(max(0, p - q)) into `out_corrected`.
    bool accept_or_resample(const SparseDist& p_target,
                            const SparseDist& q_draft,
                            int32_t draft_tok,
                            int32_t& out_corrected);

private:
    std::mt19937_64 rng_;
    std::vector<float> scratch_logits_;
    std::vector<std::pair<int32_t, float>> cand_buf_;
};

} // namespace rq
