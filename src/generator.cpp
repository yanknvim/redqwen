#include "generator.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace rq {

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Return length of the longest valid UTF-8 prefix of `s` (leaves incomplete trailing multi-byte sequence buffered)
static size_t valid_utf8_prefix_len(const std::string& s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        size_t need = 1;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { ++i; continue; } // invalid byte -> emit as-is
        if (i + need > n) break; // incomplete sequence at tail
        i += need;
    }
    return i;
}

static bool has_penalties(const SamplingParams& p) {
    return (p.repeat_penalty != 1.0f ||
            p.presence_penalty != 0.0f ||
            p.frequency_penalty != 0.0f) &&
           p.repeat_last_n > 0;
}

static bool needs_sampling(const SamplingParams& p) {
    return p.temperature > 0.0f || has_penalties(p);
}

static void append_row_penalties(int row, const int32_t* hist, int hist_len,
                                 int vocab, int repeat_last_n,
                                 std::vector<PenaltyEntry>& out_entries) {
    int start = std::max(0, hist_len - repeat_last_n);
    if (start >= hist_len) return;
    std::unordered_map<int32_t, int32_t> counts;
    counts.reserve((size_t)(hist_len - start) * 2);
    for (int i = start; i < hist_len; ++i) {
        int32_t t = hist[i];
        if (t >= 0 && t < vocab) counts[t] += 1;
    }
    for (const auto& kv : counts) {
        out_entries.push_back({row, kv.first, kv.second, 0});
    }
}

Generator::Generator(RedQwenEngine& engine, const Qwen4Tokenizer& tokenizer)
    : engine_(engine), tokenizer_(tokenizer) {
    HIP_CHECK(hipMalloc(&d_h_trunk_, (size_t)8 * 8192 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_h_last_,  (size_t)8192 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_h_cur_,   (size_t)8192 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_h_next_,  (size_t)8192 * sizeof(float)));
}

Generator::~Generator() {
    if (d_h_trunk_) hipFree(d_h_trunk_);
    if (d_h_last_)  hipFree(d_h_last_);
    if (d_h_cur_)   hipFree(d_h_cur_);
    if (d_h_next_)  hipFree(d_h_next_);
}

void Generator::set_auto_promote(bool enable, int min_tokens, const std::string& save_path) {
    auto_promote_ = enable;
    auto_promote_min_tokens_ = min_tokens;
    hot_experts_save_path_ = save_path;
}

void Generator::maybe_promote_hot_experts() {
    if (!auto_promote_) return;
    if (tokens_since_promote_ < auto_promote_min_tokens_) return;
    double t0 = now_ms();
    int swaps = engine_.promote_hot_experts(2048);
    tokens_since_promote_ = 0;
    if (swaps > 0) {
        fprintf(stderr, "[redqwen] Auto-promoted %d hot experts into VRAM in %.0f ms (VRAM hit=%.1f%%)\n",
                swaps, now_ms() - t0, engine_.get_vram_hit_rate() * 100.0);
        if (!hot_experts_save_path_.empty()) {
            engine_.save_expert_stats(hot_experts_save_path_);
        }
    }
    engine_.decay_expert_stats(0.85f);
}

// Strata-style zero-cost prompt/suffix lookup drafter: finds the most recent >= min_match
// occurrence of the current tail in `hist` and copies up to `max_draft` continuation tokens.
static int prompt_lookup_draft(const std::vector<int32_t>& hist, int max_draft, int min_match,
                               int32_t* out_drafts) {
    const int n = (int)hist.size();
    if (n < min_match + 1 || max_draft <= 0) return 0;
    const int32_t last_tok = hist[n - 1];
    // Search backwards up to 16384 tokens for most recent suffix match (longest match wins, prefer recent)
    const int search_start = std::max(min_match - 1, n - 16384);
    for (int i = n - 2; i >= search_start; --i) {
        if (hist[i] != last_tok) continue;
        int m = 1;
        while (m < min_match && hist[i - m] == hist[n - 1 - m]) ++m;
        if (m >= min_match) {
            int avail = std::min(max_draft, (n - 1) - i);
            if (avail <= 0) continue;
            for (int k = 0; k < avail; ++k) out_drafts[k] = hist[i + 1 + k];
            return avail;
        }
    }
    return 0;
}

void Generator::invalidate_cache() {
    engine_.reset_state();
    mtp_pos_ = 0;
    mtp_synced_ = false;
}

GenerationResult Generator::generate(const GenerationRequest& req) {
    GenerationResult res;
    const int vocab = engine_.cfg().n_vocab;
    const int P = (int)req.prompt_tokens.size();
    res.prompt_tokens = P;
    if (P <= 0 || req.max_tokens <= 0) {
        res.finish_reason = "length";
        return res;
    }

    if (req.sampling.seed != 0) sampler_.reseed(req.sampling.seed);

    const bool use_mtp = req.use_mtp && engine_.has_mtp() && engine_.draft_max() >= 1;
    const bool use_sampling = needs_sampling(req.sampling);
    const bool use_pen = has_penalties(req.sampling);
    if (use_sampling) {
        if ((int)h_topk_single_.size() < TOPK_K) h_topk_single_.resize(TOPK_K);
        if (use_mtp) {
            int max_b = engine_.draft_max() + 1;
            if ((int)h_topk_batch_.size() < max_b * TOPK_K) h_topk_batch_.resize((size_t)max_b * TOPK_K);
            if ((int)h_topk_draft_.size() < TOPK_K) h_topk_draft_.resize(TOPK_K);
        }
    }
    std::vector<PenaltyEntry> pen_entries;
    auto build_single_penalty = [&](const std::vector<int32_t>& h, PenaltySpec& spec) -> const PenaltySpec* {
        if (!use_pen || h.empty()) return nullptr;
        pen_entries.clear();
        append_row_penalties(0, h.data(), (int)h.size(), vocab, req.sampling.repeat_last_n, pen_entries);
        if (pen_entries.empty()) return nullptr;
        spec = {pen_entries.data(), (int)pen_entries.size(),
                req.sampling.repeat_penalty, req.sampling.frequency_penalty, req.sampling.presence_penalty};
        return &spec;
    };

    // Check exact prefix KV/SSM continuation reuse!
    int cached = 0;
    const auto& hist = engine_.token_history();
    if (engine_.pos() > 0 && engine_.pos() < P && (int)hist.size() >= engine_.pos()) {
        bool match = true;
        for (int i = 0; i < engine_.pos(); ++i) {
            if (hist[i] != req.prompt_tokens[i]) { match = false; break; }
        }
        if (match && (!use_mtp || (mtp_synced_ && mtp_pos_ == engine_.pos() - 1))) {
            cached = engine_.pos();
        }
    }
    if (cached == 0) {
        engine_.reset_state();
        mtp_pos_ = 0;
        mtp_synced_ = false;
    }
    res.cached_prompt_tokens = cached;

    // Full token history for repetition/frequency/presence penalties
    std::vector<int32_t> full_hist = req.prompt_tokens;

    // 1. Prefill uncached prompt tokens in chunks of <= 512
    double t_pf0 = now_ms();
    int32_t first_argmax = 0;
    const int max_chunk = 512;
    for (int off = cached; off < P; off += max_chunk) {
        int clen = std::min(max_chunk, P - off);
        bool is_last = (off + clen == P);
        PenaltySpec pf_pen_spec{};
        const PenaltySpec* pf_pen = (is_last && use_sampling) ? build_single_penalty(full_hist, pf_pen_spec) : nullptr;
        engine_.forward(req.prompt_tokens.data() + off, clen,
                        is_last, false, false,
                        nullptr,
                        is_last ? &first_argmax : nullptr,
                        nullptr,
                        (is_last && use_sampling) ? h_topk_single_.data() : nullptr,
                        pf_pen);

        if (use_mtp) {
            // Stitch previous chunk's last hidden state with this chunk's first token
            if (off > 0) {
                engine_.mtp_feed_accepted(&req.prompt_tokens[off], d_h_last_, off - 1, 1, nullptr, nullptr);
            }
            if (clen > 1) {
                engine_.mtp_feed_from_res_hc(req.prompt_tokens.data() + off + 1, off, clen - 1);
            }
            engine_.copy_res_hc(d_h_last_, -1);
            mtp_pos_ = off + clen - 1;
            mtp_synced_ = true;
        }
    }
    res.prefill_ms = now_ms() - t_pf0;

    // Sample first token
    int32_t cur_tok = use_sampling
        ? sampler_.sample_from_topk(h_topk_single_.data(), TOPK_K, req.sampling)
        : first_argmax;

    // Streaming UTF-8 + thinking + stop-string state
    bool in_thinking = req.parse_thinking && req.start_in_thinking;
    std::string pending_content;
    std::string pending_reasoning;
    size_t max_stop_len = 0;
    for (const auto& s : req.stop_strings) max_stop_len = std::max(max_stop_len, s.size());

    // Reasoning budget configuration: reserve room for closing phrase + final answer
    std::vector<int32_t> budget_close_tokens;
    int eff_budget = -1;
    int eff_hard_limit = -1;
    bool budget_injected = false;
    if (in_thinking && req.reasoning_budget > 0) {
        if (!req.reasoning_budget_message.empty()) {
            budget_close_tokens = tokenizer_.encode(req.reasoning_budget_message, false);
        }
        budget_close_tokens.push_back(tokenizer_.think_end_id());
        if ((int)budget_close_tokens.size() + 2 > req.max_tokens) {
            budget_close_tokens.clear();
            budget_close_tokens.push_back(tokenizer_.think_end_id());
        }
        int close_len = (int)budget_close_tokens.size();
        int min_answer = std::max(1, std::min(1024, req.max_tokens / 4));
        int max_think_for_req = std::max(1, req.max_tokens - close_len - min_answer);
        eff_budget = std::min(req.reasoning_budget, max_think_for_req);
        int grace = std::min(32, std::max(0, eff_budget / 4));
        eff_hard_limit = std::min(eff_budget + grace, std::max(eff_budget, req.max_tokens - close_len - 1));
    }

    bool stopped = false;

    auto flush_buffers = [&](bool final_flush) -> bool {
        auto flush_one = [&](std::string& buf, std::string& accum, bool is_reasoning) -> bool {
            if (buf.empty()) return true;
            // Check stop strings on content (and full text)
            if (!req.stop_strings.empty() && !is_reasoning) {
                for (const auto& st : req.stop_strings) {
                    if (st.empty()) continue;
                    size_t pos = buf.find(st);
                    if (pos != std::string::npos) {
                        std::string emit_part = buf.substr(0, pos);
                        buf.clear();
                        if (!emit_part.empty()) {
                            accum += emit_part;
                            if (req.on_delta) {
                                if (!req.on_delta(emit_part, "")) { res.finish_reason = "abort"; stopped = true; return false; }
                            }
                        }
                        res.finish_reason = "stop";
                        stopped = true;
                        return false;
                    }
                }
            }

            size_t avail = final_flush ? buf.size() : valid_utf8_prefix_len(buf);
            if (!final_flush && !is_reasoning && max_stop_len > 1) {
                size_t hold = max_stop_len - 1;
                if (avail > hold) avail = valid_utf8_prefix_len(buf.substr(0, avail - hold));
                else avail = 0;
            }
            if (avail == 0) return true;
            std::string chunk = buf.substr(0, avail);
            buf.erase(0, avail);
            accum += chunk;
            if (req.on_delta) {
                bool ok = is_reasoning ? req.on_delta("", chunk) : req.on_delta(chunk, "");
                if (!ok) { res.finish_reason = "abort"; stopped = true; return false; }
            }
            return true;
        };
        if (!flush_one(pending_reasoning, res.reasoning_content, true)) return false;
        if (!flush_one(pending_content, res.content, false)) return false;
        return true;
    };

    auto emit_token = [&](int32_t tok) -> bool {
        if (tokenizer_.is_stop_token(tok)) {
            res.finish_reason = "stop";
            stopped = true;
            return false;
        }
        res.completion_tokens += 1;
        total_generated_tokens_ += 1;
        tokens_since_promote_ += 1;
        full_hist.push_back(tok);

        if (req.parse_thinking) {
            if (tok == tokenizer_.think_start_id()) {
                in_thinking = true;
                if (res.completion_tokens >= req.max_tokens) {
                    res.finish_reason = "length";
                    stopped = true;
                    return false;
                }
                return true;
            }
            if (tok == tokenizer_.think_end_id()) {
                flush_buffers(true);
                in_thinking = false;
                if (!stopped && res.completion_tokens >= req.max_tokens) {
                    res.finish_reason = "length";
                    stopped = true;
                    return false;
                }
                return !stopped;
            }
        }

        std::string piece = tokenizer_.decode_token(tok);
        if (in_thinking) {
            res.thinking_tokens += 1;
            pending_reasoning += piece;
        } else {
            pending_content += piece;
        }

        if (!flush_buffers(false)) return false;
        if (res.completion_tokens >= req.max_tokens) {
            res.finish_reason = "length";
            stopped = true;
            return false;
        }
        return true;
    };

    auto is_clean_boundary = [&](int32_t tok) -> bool {
        std::string piece = tokenizer_.decode_token(tok);
        if (piece.find('\n') != std::string::npos) return true;
        if (!piece.empty()) {
            char last = piece.back();
            if (last == '.' || last == '!' || last == '?') return true;
        }
        if (piece.size() >= 3 && piece.compare(piece.size() - 3, 3, "\xe3\x80\x82") == 0) return true; // "。"
        return false;
    };

    auto should_force_close = [&](int32_t last_tok) -> bool {
        if (!in_thinking || budget_injected || eff_budget <= 0) return false;
        if (res.thinking_tokens < eff_budget) return false;
        if (res.thinking_tokens >= eff_hard_limit) return true;
        return is_clean_boundary(last_tok);
    };

    // Inject transition message + </think>, advance trunk & MTP state, and sample the first answer token.
    // `include_cur_tok`: true when `cur_tok` has been emitted but not yet fed into trunk.
    auto force_close_thinking = [&](bool include_cur_tok) -> bool {
        budget_injected = true;
        res.thinking_budget_hit = true;

        std::vector<int32_t> feed;
        feed.reserve(budget_close_tokens.size() + (include_cur_tok ? 1 : 0));
        if (include_cur_tok) feed.push_back(cur_tok);

        for (int32_t tok : budget_close_tokens) {
            feed.push_back(tok);
            if (!emit_token(tok)) return false;
        }

        const int F = (int)feed.size();
        if (F <= 0) return !stopped;
        if (engine_.pos() + F >= engine_.max_ctx()) {
            res.finish_reason = "length";
            stopped = true;
            return false;
        }

        int32_t next_argmax = 0;
        for (int off = 0; off < F; off += max_chunk) {
            int clen = std::min(max_chunk, F - off);
            bool is_last = (off + clen == F);
            int pos_before = engine_.pos();
            PenaltySpec fc_pen_spec{};
            const PenaltySpec* fc_pen = (is_last && use_sampling) ? build_single_penalty(full_hist, fc_pen_spec) : nullptr;
            engine_.forward(feed.data() + off, clen,
                            is_last, false, false,
                            nullptr,
                            is_last ? &next_argmax : nullptr,
                            nullptr,
                            (is_last && use_sampling) ? h_topk_single_.data() : nullptr,
                            fc_pen);
            if (use_mtp) {
                engine_.mtp_feed_accepted(&feed[off], d_h_last_, mtp_pos_, 1, nullptr, nullptr);
                if (clen > 1) {
                    engine_.mtp_feed_from_res_hc(feed.data() + off + 1, pos_before, clen - 1);
                }
                engine_.copy_res_hc(d_h_last_, -1);
                mtp_pos_ = pos_before + clen - 1;
                mtp_synced_ = true;
            }
        }

        int32_t next_tok = use_sampling
            ? sampler_.sample_from_topk(h_topk_single_.data(), TOPK_K, req.sampling)
            : next_argmax;
        cur_tok = next_tok;
        return emit_token(cur_tok);
    };

    // Emit the first generated token immediately!
    double t_dec0 = now_ms();
    if (!emit_token(cur_tok)) {
        flush_buffers(true);
        res.decode_ms = now_ms() - t_dec0;
        return res;
    }
    if (should_force_close(cur_tok)) {
        if (!force_close_thinking(true)) {
            flush_buffers(true);
            res.decode_ms = now_ms() - t_dec0;
            return res;
        }
    }

    // 2. Decode loop
    if (use_mtp) {
        const int K = engine_.draft_max();
        const float min_p = engine_.spec_min_p();
        const bool use_lookup = engine_.enable_prompt_lookup() && !use_sampling;
        std::vector<int32_t> vt(K + 1);
        std::vector<int32_t> tnext(K + 1);
        std::vector<SparseDist> q_dists(K);
        SparseDist p_dist;

        while (!stopped && engine_.pos() + K + 1 <= engine_.max_ctx()) {
            vt[0] = cur_tok;
            int n_draft = 0;
            bool used_lookup = false;

            // 1. Try zero-cost Prompt Lookup drafting first (greedy mode: 0 ms overhead!)
            if (use_lookup) {
                n_draft = prompt_lookup_draft(full_hist, K, 3, vt.data() + 1);
                used_lookup = (n_draft > 0);
            }

            // 2. Otherwise draft up to K tokens on blk.40 (~0.25 ms each, 100% VRAM!)
            //    With Strata-style confidence early stopping (--spec-min-p)
            if (n_draft == 0) {
                int32_t dt_tok = cur_tok;
                HIP_CHECK(hipMemcpy(d_h_cur_, d_h_last_, 8192 * sizeof(float), hipMemcpyDeviceToDevice));
                float *hi = d_h_cur_, *ho = d_h_next_;

                PenaltySpec draft_pen_spec{};
                const PenaltySpec* draft_pen = use_sampling ? build_single_penalty(full_hist, draft_pen_spec) : nullptr;

                for (int k = 0; k < K; ++k) {
                    float dprob = 1.0f;
                    int32_t argm = engine_.mtp_draft_step(
                        dt_tok, hi, ho, mtp_pos_ + k,
                        nullptr,
                        (!use_sampling && min_p > 0.0f) ? &dprob : nullptr,
                        use_sampling ? h_topk_draft_.data() : nullptr,
                        draft_pen);
                    if (use_sampling) {
                        sampler_.build_dist_from_topk(h_topk_draft_.data(), TOPK_K, req.sampling, q_dists[k]);
                        dt_tok = sampler_.sample_from_dist(q_dists[k]);
                        if (min_p > 0.0f) {
                            dprob = q_dists[k].prob_of(dt_tok);
                        }
                    } else {
                        dt_tok = argm;
                    }
                    if (min_p > 0.0f && dprob < min_p) {
                        break; // Low confidence: skip extending draft chain!
                    }
                    vt[k + 1] = dt_tok;
                    ++n_draft;
                    std::swap(hi, ho);
                }
            }
            res.mtp_drafted += n_draft;

            // Verify all n_draft + 1 tokens in ONE 40-layer HIP Graph pass!
            const int B_ver = n_draft + 1;
            int pos_before = engine_.pos();
            PenaltySpec ver_pen_spec{};
            const PenaltySpec* ver_pen = nullptr;
            if (use_sampling && use_pen) {
                pen_entries.clear();
                std::vector<int32_t> ver_hist = full_hist;
                for (int k = 0; k < B_ver; ++k) {
                    append_row_penalties(k, ver_hist.data(), (int)ver_hist.size(), vocab, req.sampling.repeat_last_n, pen_entries);
                    if (k < n_draft) ver_hist.push_back(vt[k + 1]);
                }
                if (!pen_entries.empty()) {
                    ver_pen_spec = {pen_entries.data(), (int)pen_entries.size(),
                                    req.sampling.repeat_penalty, req.sampling.frequency_penalty, req.sampling.presence_penalty};
                    ver_pen = &ver_pen_spec;
                }
            }
            engine_.forward(vt.data(), B_ver, true, true, n_draft > 0,
                            nullptr,
                            tnext.data(), d_h_trunk_,
                            use_sampling ? h_topk_batch_.data() : nullptr,
                            ver_pen);

            // Verify drafts (exact argmax if greedy, GPU top-64 rejection sampling if temp > 0!)
            int na = 0;
            int32_t bonus = 0;
            if (!use_sampling) {
                for (int k = 0; k < n_draft; ++k) {
                    if (tnext[k] == vt[k + 1]) ++na;
                    else break;
                }
                bonus = tnext[na];
            } else {
                bool rejected = false;
                for (int k = 0; k < n_draft; ++k) {
                    sampler_.build_dist_from_topk(h_topk_batch_.data() + (size_t)k * TOPK_K, TOPK_K,
                                                  req.sampling, p_dist);
                    int32_t corr = 0;
                    if (sampler_.accept_or_resample(p_dist, q_dists[k], vt[k + 1], corr)) {
                        ++na;
                    } else {
                        bonus = corr;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    sampler_.build_dist_from_topk(h_topk_batch_.data() + (size_t)n_draft * TOPK_K, TOPK_K,
                                                  req.sampling, p_dist);
                    bonus = sampler_.sample_from_dist(p_dist);
                }
            }
            res.mtp_accepted += na;

            // Emit accepted draft tokens + bonus token, tracking exact committed count for rollback
            int committed_drafts = 0;
            bool stopped_mid = false;
            bool force_close_mid = false;
            for (int k = 0; k < na; ++k) {
                if (!emit_token(vt[k + 1])) {
                    stopped_mid = true;
                    if (!tokenizer_.is_stop_token(vt[k + 1])) committed_drafts = k + 1;
                    else committed_drafts = k;
                    break;
                }
                committed_drafts = k + 1;
                if (should_force_close(vt[k + 1])) {
                    force_close_mid = true;
                    break;
                }
            }

            if (stopped_mid || force_close_mid) {
                if (committed_drafts < n_draft) {
                    engine_.rollback_to_snapshot(committed_drafts, pos_before + committed_drafts + 1);
                }
                if (used_lookup) {
                    engine_.mtp_feed_accepted(&vt[0], d_h_last_, mtp_pos_, 1, nullptr, nullptr);
                }
                if (committed_drafts > 0) {
                    engine_.mtp_feed_accepted(vt.data() + 1, d_h_trunk_, mtp_pos_ + 1, committed_drafts, nullptr, nullptr);
                }
                HIP_CHECK(hipMemcpy(d_h_last_, d_h_trunk_ + (size_t)committed_drafts * 8192,
                                    8192 * sizeof(float), hipMemcpyDeviceToDevice));
                mtp_pos_ += committed_drafts + 1;
                if (stopped_mid) break;
                if (!force_close_thinking(false)) break;
                continue;
            }

            // Commit all `na` accepted drafts + `vt[0]` in trunk & MTP (skip 60MB D2D rollback when all accepted!)
            if (na < n_draft) {
                engine_.rollback_to_snapshot(na, pos_before + na + 1);
            }
            if (used_lookup) {
                engine_.mtp_feed_accepted(&vt[0], d_h_last_, mtp_pos_, 1, nullptr, nullptr);
            }
            if (na > 0) {
                engine_.mtp_feed_accepted(vt.data() + 1, d_h_trunk_, mtp_pos_ + 1, na, nullptr, nullptr);
            }
            HIP_CHECK(hipMemcpy(d_h_last_, d_h_trunk_ + (size_t)na * 8192,
                                8192 * sizeof(float), hipMemcpyDeviceToDevice));
            mtp_pos_ += na + 1;

            // Emit bonus token (will be fed into trunk on next step if continuing)
            cur_tok = bonus;
            if (!emit_token(cur_tok)) break;
            if (should_force_close(cur_tok)) {
                if (!force_close_thinking(true)) break;
            }
        }
    } else {
        // Non-MTP fast single-token HIP Graph decode
        while (!stopped && engine_.pos() < engine_.max_ctx()) {
            int32_t next_argmax = 0;
            PenaltySpec dec_pen_spec{};
            const PenaltySpec* dec_pen = use_sampling ? build_single_penalty(full_hist, dec_pen_spec) : nullptr;
            engine_.forward(&cur_tok, 1, true, false, false,
                            nullptr,
                            &next_argmax,
                            nullptr,
                            use_sampling ? h_topk_single_.data() : nullptr,
                            dec_pen);
            int32_t next_tok = use_sampling
                ? sampler_.sample_from_topk(h_topk_single_.data(), TOPK_K, req.sampling)
                : next_argmax;
            cur_tok = next_tok;
            if (!emit_token(cur_tok)) break;
            if (should_force_close(cur_tok)) {
                if (!force_close_thinking(true)) break;
            }
        }
    }

    flush_buffers(true);
    res.decode_ms = now_ms() - t_dec0;
    return res;
}

} // namespace rq
