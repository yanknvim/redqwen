#include "sampler.hpp"
#include "hip_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace rq {

Sampler::Sampler(uint64_t seed) {
    reseed(seed);
}

void Sampler::reseed(uint64_t seed) {
    if (seed == 0) {
        std::random_device rd;
        seed = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    }
    rng_.seed(seed);
}

static bool has_penalties(const SamplingParams& p) {
    return (p.repeat_penalty != 1.0f || p.presence_penalty != 0.0f || p.frequency_penalty != 0.0f) &&
           p.repeat_last_n > 0;
}

void Sampler::build_dist(const float* logits, int vocab_size,
                         const SamplingParams& params,
                         const int32_t* history, int hist_len,
                         SparseDist& out_dist) {
    out_dist.items.clear();
    if (vocab_size <= 0) return;

    const float* src = logits;
    if (has_penalties(params) && history && hist_len > 0) {
        scratch_logits_.resize((size_t)vocab_size);
        std::memcpy(scratch_logits_.data(), logits, (size_t)vocab_size * sizeof(float));
        int start = std::max(0, hist_len - params.repeat_last_n);
        std::unordered_map<int32_t, int> counts;
        counts.reserve((size_t)(hist_len - start) * 2);
        for (int i = start; i < hist_len; ++i) {
            int32_t t = history[i];
            if (t >= 0 && t < vocab_size) counts[t] += 1;
        }
        for (const auto& kv : counts) {
            float& v = scratch_logits_[kv.first];
            if (params.repeat_penalty != 1.0f) {
                v = (v > 0.0f) ? (v / params.repeat_penalty) : (v * params.repeat_penalty);
            }
            v -= (float)kv.second * params.frequency_penalty + params.presence_penalty;
        }
        src = scratch_logits_.data();
    }

    // Find max logit
    float max_v = -1e30f;
    int32_t argmax_i = 0;
    for (int i = 0; i < vocab_size; ++i) {
        float v = src[i];
        if (v > max_v) { max_v = v; argmax_i = i; }
    }

    if (params.temperature <= 0.0f) {
        out_dist.items.push_back({argmax_i, 1.0f});
        return;
    }

    const float inv_temp = 1.0f / params.temperature;
    // Fast pruning: anything > 32 * temp below max_v has exp(-32) < 1.3e-14 (negligible in FP32)
    const float cutoff = max_v - 32.0f * params.temperature;

    cand_buf_.clear();
    for (int i = 0; i < vocab_size; ++i) {
        float v = src[i];
        if (v >= cutoff) cand_buf_.push_back({i, v});
    }
    if (cand_buf_.empty()) {
        out_dist.items.push_back({argmax_i, 1.0f});
        return;
    }

    // Apply top_k if enabled
    int k_limit = (params.top_k > 0 && params.top_k < (int)cand_buf_.size())
                  ? params.top_k : (int)cand_buf_.size();
    auto cmp_desc = [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
        return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
    };
    if (k_limit < (int)cand_buf_.size()) {
        std::nth_element(cand_buf_.begin(), cand_buf_.begin() + k_limit, cand_buf_.end(), cmp_desc);
        cand_buf_.resize((size_t)k_limit);
    }
    std::sort(cand_buf_.begin(), cand_buf_.end(), cmp_desc);

    // Softmax over surviving candidates
    double sum_p = 0.0;
    for (auto& kv : cand_buf_) {
        float p = std::exp((kv.second - max_v) * inv_temp);
        kv.second = p;
        sum_p += (double)p;
    }
    if (sum_p <= 0.0) {
        out_dist.items.push_back({argmax_i, 1.0f});
        return;
    }
    float inv_sum = (float)(1.0 / sum_p);
    for (auto& kv : cand_buf_) kv.second *= inv_sum;

    // Apply min_p (relative to top probability)
    if (params.min_p > 0.0f && params.min_p < 1.0f) {
        float thresh = cand_buf_[0].second * params.min_p;
        size_t keep = 1;
        while (keep < cand_buf_.size() && cand_buf_[keep].second >= thresh) ++keep;
        cand_buf_.resize(keep);
    }

    // Apply top_p (nucleus sampling)
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < cand_buf_.size(); ++keep) {
            cum += cand_buf_[keep].second;
            if (cum >= params.top_p) { ++keep; break; }
        }
        if (keep < 1) keep = 1;
        cand_buf_.resize(keep);
    }

    // Renormalize final distribution
    double final_sum = 0.0;
    for (const auto& kv : cand_buf_) final_sum += (double)kv.second;
    float inv_f = final_sum > 0.0 ? (float)(1.0 / final_sum) : 1.0f;
    out_dist.items.reserve(cand_buf_.size());
    for (const auto& kv : cand_buf_) {
        out_dist.items.push_back({kv.first, kv.second * inv_f});
    }
}

void Sampler::build_dist_from_topk(const TopKItem* items, int n_items,
                                   const SamplingParams& params,
                                   SparseDist& out_dist) {
    out_dist.items.clear();
    if (!items || n_items <= 0) return;

    // Count valid items (items are already sorted descending by (val, -id))
    int valid_n = 0;
    while (valid_n < n_items && items[valid_n].id >= 0 && items[valid_n].id != 0x7fffffff) {
        ++valid_n;
    }
    if (valid_n == 0) return;

    if (params.temperature <= 0.0f) {
        out_dist.items.push_back({items[0].id, 1.0f});
        return;
    }

    const float max_v = items[0].val;
    const float inv_temp = 1.0f / params.temperature;
    const float cutoff = max_v - 32.0f * params.temperature;
    int k_limit = (params.top_k > 0 && params.top_k < valid_n) ? params.top_k : valid_n;

    cand_buf_.clear();
    for (int i = 0; i < k_limit; ++i) {
        if (items[i].val < cutoff) break;
        cand_buf_.push_back({items[i].id, items[i].val});
    }
    if (cand_buf_.empty()) {
        out_dist.items.push_back({items[0].id, 1.0f});
        return;
    }

    // Softmax over surviving candidates
    double sum_p = 0.0;
    for (auto& kv : cand_buf_) {
        float p = std::exp((kv.second - max_v) * inv_temp);
        kv.second = p;
        sum_p += (double)p;
    }
    if (sum_p <= 0.0) {
        out_dist.items.push_back({items[0].id, 1.0f});
        return;
    }
    float inv_sum = (float)(1.0 / sum_p);
    for (auto& kv : cand_buf_) kv.second *= inv_sum;

    // Apply min_p (relative to top probability)
    if (params.min_p > 0.0f && params.min_p < 1.0f) {
        float thresh = cand_buf_[0].second * params.min_p;
        size_t keep = 1;
        while (keep < cand_buf_.size() && cand_buf_[keep].second >= thresh) ++keep;
        cand_buf_.resize(keep);
    }

    // Apply top_p (nucleus sampling)
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < cand_buf_.size(); ++keep) {
            cum += cand_buf_[keep].second;
            if (cum >= params.top_p) { ++keep; break; }
        }
        if (keep < 1) keep = 1;
        cand_buf_.resize(keep);
    }

    // Renormalize final distribution
    double final_sum = 0.0;
    for (const auto& kv : cand_buf_) final_sum += (double)kv.second;
    float inv_f = final_sum > 0.0 ? (float)(1.0 / final_sum) : 1.0f;
    out_dist.items.reserve(cand_buf_.size());
    for (const auto& kv : cand_buf_) {
        out_dist.items.push_back({kv.first, kv.second * inv_f});
    }
}

int32_t Sampler::sample_from_topk(const TopKItem* items, int n_items,
                                  const SamplingParams& params) {
    if (!items || n_items <= 0) return 0;
    if (params.temperature <= 0.0f) return items[0].id;
    SparseDist dist;
    build_dist_from_topk(items, n_items, params, dist);
    return sample_from_dist(dist);
}

int32_t Sampler::sample_from_dist(const SparseDist& dist) {
    if (dist.items.empty()) return 0;
    if (dist.items.size() == 1) return dist.items[0].first;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double r = u01(rng_);
    double cum = 0.0;
    for (const auto& kv : dist.items) {
        cum += (double)kv.second;
        if (r < cum) return kv.first;
    }
    return dist.items.back().first;
}

int32_t Sampler::sample(const float* logits, int vocab_size,
                        const SamplingParams& params,
                        const int32_t* history, int hist_len) {
    if (params.temperature <= 0.0f && !has_penalties(params)) {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int i = 0; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
        return best_i;
    }
    SparseDist dist;
    build_dist(logits, vocab_size, params, history, hist_len, dist);
    return sample_from_dist(dist);
}

bool Sampler::accept_or_resample(const SparseDist& p_target,
                                 const SparseDist& q_draft,
                                 int32_t draft_tok,
                                 int32_t& out_corrected) {
    float p = p_target.prob_of(draft_tok);
    float q = q_draft.prob_of(draft_tok);

    // If p >= q (including q == 0 && p > 0), accept with probability 1
    if (q <= 0.0f) {
        if (p > 0.0f) return true;
    } else if (p >= q) {
        return true;
    } else {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        if (u01(rng_) < (double)p / (double)q) return true;
    }

    // Rejected: sample from normalized residual max(0, p_target(x) - q_draft(x))
    SparseDist residual;
    residual.items.reserve(p_target.items.size());
    double sum_r = 0.0;
    for (const auto& kv : p_target.items) {
        float diff = kv.second - q_draft.prob_of(kv.first);
        if (diff > 0.0f) {
            residual.items.push_back({kv.first, diff});
            sum_r += (double)diff;
        }
    }
    if (sum_r <= 1e-12 || residual.items.empty()) {
        // Numerical edge case: fall back to direct sample from p_target
        out_corrected = sample_from_dist(p_target);
        return false;
    }
    float inv_r = (float)(1.0 / sum_r);
    for (auto& kv : residual.items) kv.second *= inv_r;
    out_corrected = sample_from_dist(residual);
    return false;
}

} // namespace rq
