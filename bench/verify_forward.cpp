#include "../src/model.hpp"
#include <cstdio>
#include <chrono>
#include <vector>
#include <string>

static double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    rq::EngineOptions opts;
    opts.model_path = "/home/yank/gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    opts.mtp_path   = "/home/yank/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf";
    opts.max_ctx    = 32768;
    opts.enable_mtp = true;
    opts.enable_hybrid_cpu = true;
    opts.cpu_ram_share = 0.60f;
    if (argc > 1) opts.cpu_ram_share = std::atof(argv[1]);
    if (argc > 2) opts.max_ctx = std::atoi(argv[2]);

    rq::RedQwenEngine eng;
    double t_load0 = now_sec();
    if (!eng.init(opts)) return 1;
    printf("Load time: %.2f s\n", now_sec() - t_load0);

    // Pull vocab strings from GGUF for printing tokens
    const auto* vkv = eng.gguf().get_kv("tokenizer.ggml.tokens");
    auto tok_str = [&](int32_t id) -> std::string {
        if (!vkv || id < 0 || (size_t)id >= vkv->arr_str.size()) return "<unk>";
        std::string s = vkv->arr_str[id];
        // Replace GPT2 space marker Ġ (0xC4 0xA0) with ' ' and Ċ (0xC4 0x8A) with '\n'
        std::string out;
        for (size_t i = 0; i < s.size(); ++i) {
            if ((uint8_t)s[i] == 0xC4 && i + 1 < s.size() && (uint8_t)s[i+1] == 0xA0) {
                out.push_back(' '); ++i;
            } else if ((uint8_t)s[i] == 0xC4 && i + 1 < s.size() && (uint8_t)s[i+1] == 0x8A) {
                out.push_back('\n'); ++i;
            } else {
                out.push_back(s[i]);
            }
        }
        return out;
    };

    // Test 1: Exact greedy match vs llama.cpp b12966 on "The capital of Japan is" -> [760, 6511, 314, 6124, 369]
    std::vector<int32_t> prompt = {760, 6511, 314, 6124, 369};
    int32_t next_tok = -1;
    printf("\n=== Test 1: Greedy generation (no MTP) ===\nThe capital of Japan is");
    eng.forward(prompt.data(), (int)prompt.size(), true, false, false, nullptr, &next_tok);

    std::vector<int32_t> gen_tokens;
    double t0 = now_sec();
    for (int step = 0; step < 32; ++step) {
        gen_tokens.push_back(next_tok);
        printf("%s", tok_str(next_tok).c_str());
        fflush(stdout);
        if (next_tok == 248046 || next_tok == 248044) break;
        eng.forward(&next_tok, 1, true, false, false, nullptr, &next_tok);
    }
    double dt = now_sec() - t0;
    printf("\n[Generated %zu tokens in %.3f s = %.2f tok/s | VRAM hit rate = %.1f%%]\n",
           gen_tokens.size(), dt, gen_tokens.size() / dt, eng.get_vram_hit_rate() * 100.0);

    // Test 2: Sustained 128-token decode benchmark (no MTP)
    eng.reset_state();
    eng.reset_expert_stats();
    std::vector<int32_t> p2 = {760, 6511, 314, 6124, 369};
    eng.forward(p2.data(), (int)p2.size(), true, false, false, nullptr, &next_tok);
    // Warmup 10 tokens
    for (int i = 0; i < 10; ++i) eng.forward(&next_tok, 1, true, false, false, nullptr, &next_tok);

    int N_DEC = 100;
    t0 = now_sec();
    for (int i = 0; i < N_DEC; ++i) {
        int32_t feed = (next_tok == 248046 || next_tok == 248044) ? 760 : next_tok;
        eng.forward(&feed, 1, true, false, false, nullptr, &next_tok);
    }
    dt = now_sec() - t0;
    printf("\n=== Test 2: Sustained decode (NO MTP, %d toks) ===\n", N_DEC);
    printf("  %.2f tok/s  (%.2f ms/tok) | VRAM hit rate = %.1f%%\n",
           N_DEC / dt, dt * 1000.0 / N_DEC, eng.get_vram_hit_rate() * 100.0);

    // Test 3: MTP Speculative Decoding (draft_max = 3)
    if (eng.has_mtp()) {
        eng.reset_state();
        float* d_h_trunk = nullptr;
        float* d_h_cur   = nullptr;
        float* d_h_next  = nullptr;
        HIP_CHECK(hipMalloc(&d_h_trunk, 8 * 8192 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_h_cur,   8192 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_h_next,  8192 * sizeof(float)));

        printf("\n=== Test 3: MTP Greedy Generation (draft_max=3) ===\nThe capital of Japan is");
        std::vector<int32_t> p3 = {760, 6511, 314, 6124, 369};
        // Prefill prompt tokens (capture last h_trunk)
        // Wait: MTP needs h_trunk of each token? Let's prefill p3[0..len-2], then p3[len-1] or capture all!
        // Actually for prompt of length 5, forward with d_h_nextn_out captures all 5 h_trunk!
        // MTP position i predicts token i+2 from (tok[i+1], h_trunk[i]).
        // So for prompt [t0, t1, t2, t3, t4] predicting t5:
        //   feed MTP with pairs (t1, h0), (t2, h1), (t3, h2), (t4, h3) at mtp_pos 0..3 -> updates MTP KV!
        //   then feed (t5, h4) at mtp_pos 4 -> predicts draft t6!
        int32_t cur_tok = -1;
        eng.forward(p3.data(), (int)p3.size(), true, false, false, nullptr, &cur_tok, d_h_trunk);
        // Feed MTP KV with (p3[1..4], h_trunk[0..3])
        if (p3.size() > 1) {
            eng.mtp_feed_accepted(p3.data() + 1, d_h_trunk, 0, (int)p3.size() - 1, nullptr, nullptr);
        }
        int mtp_pos = (int)p3.size() - 1;
        HIP_CHECK(hipMemcpy(d_h_cur, d_h_trunk + (p3.size() - 1) * 8192, 8192 * 4, hipMemcpyDeviceToDevice));

        int total_emitted = 0;
        int total_drafted = 0;
        int total_accepted = 0;
        int draft_max = 3;
        t0 = now_sec();
        std::vector<int32_t> mtp_gen;

        while (total_emitted < 32) {
            // 1. Draft up to draft_max tokens using blk.40 in VRAM
            int32_t verify_toks[4];
            verify_toks[0] = cur_tok;
            int32_t dtok = cur_tok;
            float* h_in = d_h_cur;
            float* h_out = d_h_next;
            for (int k = 0; k < draft_max; ++k) {
                dtok = eng.mtp_draft_step(dtok, h_in, h_out, mtp_pos + k);
                verify_toks[k + 1] = dtok;
                std::swap(h_in, h_out);
            }
            total_drafted += draft_max;

            // 2. Verify all (1 + draft_max) tokens in ONE batched trunk forward pass!
            int pos_before = eng.pos();
            int32_t target_next[4];
            eng.forward(verify_toks, 1 + draft_max, true, true, true, nullptr, target_next, d_h_trunk);

            // 3. Greedy acceptance check!
            int n_acc = 0;
            for (int k = 0; k < draft_max; ++k) {
                if (target_next[k] == verify_toks[k + 1]) {
                    ++n_acc;
                } else {
                    break;
                }
            }
            total_accepted += n_acc;

            // Emit verify_toks[0 .. n_acc] + bonus token target_next[n_acc]
            // Wait: verify_toks[0] was ALREADY predicted before this step, so we emit verify_toks[0..n_acc]!
            bool hit_eos = false;
            for (int k = 0; k <= n_acc; ++k) {
                int32_t tok = verify_toks[k];
                mtp_gen.push_back(tok);
                printf("%s", tok_str(tok).c_str());
                fflush(stdout);
                ++total_emitted;
                if (tok == 248046 || tok == 248044) { hit_eos = true; break; }
            }
            if (hit_eos) break;

            int32_t bonus_tok = target_next[n_acc];
            // Rollback trunk state to snapshot[n_acc] (after verify_toks[0..n_acc] = n_acc+1 tokens!)
            eng.rollback_to_snapshot(n_acc, pos_before + n_acc + 1);

            // Sync MTP KV for accepted positions (verify_toks[1..n_acc] paired with d_h_trunk[0..n_acc-1])
            // Wait: verify_toks[0] was already fed into MTP at mtp_pos during step k=0 of drafting!
            // Actually during drafting, mtp_draft_step fed (verify_toks[0], d_h_cur) at mtp_pos (using EXACT trunk h!),
            // then (verify_toks[1], d_h_draft0) at mtp_pos+1 (using draft h, NOT trunk h!).
            // So to keep MTP KV 100% synced with trunk h, re-feed (verify_toks[1..n_acc], d_h_trunk[0..n_acc-1]) at mtp_pos+1..mtp_pos+n_acc!
            if (n_acc > 0) {
                eng.mtp_feed_accepted(verify_toks + 1, d_h_trunk, mtp_pos + 1, n_acc, nullptr, nullptr);
            }
            mtp_pos += n_acc + 1;
            HIP_CHECK(hipMemcpy(d_h_cur, d_h_trunk + (size_t)n_acc * 8192, 8192 * 4, hipMemcpyDeviceToDevice));
            cur_tok = bonus_tok;
        }
        dt = now_sec() - t0;
        printf("\n[MTP: %d toks in %.3f s = %.2f tok/s | accept=%d/%d (%.1f%%)]\n",
               total_emitted, dt, total_emitted / dt,
               total_accepted, total_drafted,
               total_drafted > 0 ? 100.0 * total_accepted / total_drafted : 0.0);

        bool exact_match = (mtp_gen == gen_tokens);
        printf("[MTP vs Non-MTP greedy exact match: %s (%zu vs %zu tokens)]\n",
               exact_match ? "PASS!" : "DIFF!", mtp_gen.size(), gen_tokens.size());

        HIP_CHECK(hipFree(d_h_trunk));
        HIP_CHECK(hipFree(d_h_cur));
        HIP_CHECK(hipFree(d_h_next));
    }

    return 0;
}
