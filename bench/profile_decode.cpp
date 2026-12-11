#include "../src/model.hpp"
#include <cstdio>
#include <chrono>
#include <vector>

static double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    rq::EngineOptions opts;
    opts.model_path = "/home/yank/gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    opts.mtp_path   = "/home/yank/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf";
    opts.max_ctx    = 131072;
    opts.enable_mtp = true;
    opts.enable_hybrid_cpu = true;
    opts.cpu_ram_share = 0.60f;

    rq::RedQwenEngine eng;
    double t0 = now_sec();
    if (!eng.init(opts)) return 1;
    printf("Sequential load time (ctx=131072, MTP=ON): %.2f s\n", now_sec() - t0);

    // Warmup & collect expert frequency stats on 150 tokens
    std::vector<int32_t> prompt = {760, 6511, 314, 6124, 369};
    int32_t tok = 0;
    eng.forward(prompt.data(), (int)prompt.size(), true, false, false, nullptr, &tok);
    for (int i = 0; i < 150; ++i) {
        int32_t f = (tok == 248046 || tok == 248044) ? (760 + (i % 50)) : tok;
        eng.forward(&f, 1, true, false, false, nullptr, &tok);
    }

    // Profile breakdown on warm tokens
    printf("\n=== Per-Component Breakdown (single token, before hot-expert promo) ===\n");
    for (float s : {0.0f, 0.50f, 0.65f, 1.0f}) {
        eng.set_cpu_ram_share(s);
        eng.profile_single_token(760);
    }

    // Sweep cpu_ram_share on sustained decode (no MTP, 80 tokens)
    printf("\n=== Sustained Decode Sweep (NO MTP, ctx=131072, 80 warm toks) ===\n");
    for (float s : {0.0f, 0.35f, 0.50f, 0.60f, 0.70f, 0.85f, 1.0f}) {
        eng.set_cpu_ram_share(s);
        eng.reset_expert_stats();
        double ts = now_sec();
        for (int i = 0; i < 80; ++i) {
            int32_t f = (tok == 248046 || tok == 248044) ? 760 : tok;
            eng.forward(&f, 1, true, false, false, nullptr, &tok);
        }
        double dt = now_sec() - ts;
        printf("  share=%.2f: %6.2f tok/s (%5.2f ms/tok) | VRAM hit=%.1f%%\n",
               s, 80.0 / dt, dt * 1000.0 / 80.0, eng.get_vram_hit_rate() * 100.0);
    }

    // Test hot-expert promotion!
    printf("\n=== Hot-Expert VRAM Promotion ===\n");
    double tp0 = now_sec();
    int swaps = eng.promote_hot_experts(4096);
    printf("  Promoted %d hot experts into VRAM in %.2f s\n", swaps, now_sec() - tp0);
    eng.save_expert_stats("/home/yank/sandbox/redqwen/hot_experts.txt");

    eng.set_cpu_ram_share(0.60f);
    eng.reset_expert_stats();
    double ts = now_sec();
    for (int i = 0; i < 80; ++i) {
        int32_t f = (tok == 248046 || tok == 248044) ? 760 : tok;
        eng.forward(&f, 1, true, false, false, nullptr, &tok);
    }
    double dt = now_sec() - ts;
    printf("  After promo (share=0.60): %6.2f tok/s (%5.2f ms/tok) | VRAM hit=%.1f%%\n",
           80.0 / dt, dt * 1000.0 / 80.0, eng.get_vram_hit_rate() * 100.0);
    eng.profile_single_token(760);

    // Measure MTP sustained decode on a longer prompt (generate ~120 tokens with draft_max=3)
    for (float mshare : {0.65f, 0.85f, 1.00f}) {
        printf("\n=== MTP Sustained Decode (draft_max=3, share=%.2f, ctx=131072) ===\n", mshare);
        eng.reset_state();
        eng.set_cpu_ram_share(mshare);
        float *d_h_trunk, *d_h_cur, *d_h_next;
        HIP_CHECK(hipMalloc(&d_h_trunk, 8 * 8192 * 4));
        HIP_CHECK(hipMalloc(&d_h_cur,   8192 * 4));
        HIP_CHECK(hipMalloc(&d_h_next,  8192 * 4));

        std::vector<int32_t> p3 = {760, 6511, 314, 6124, 369};
        int32_t cur_tok = 0;
        eng.forward(p3.data(), (int)p3.size(), true, false, false, nullptr, &cur_tok, d_h_trunk);
        eng.mtp_feed_accepted(p3.data() + 1, d_h_trunk, 0, (int)p3.size() - 1, nullptr, nullptr);
        int mtp_pos = (int)p3.size() - 1;
        HIP_CHECK(hipMemcpy(d_h_cur, d_h_trunk + (p3.size() - 1) * 8192, 8192 * 4, hipMemcpyDeviceToDevice));

        int emitted = 0, drafted = 0, accepted = 0, steps = 0;
        double tm0 = now_sec();
        while (emitted < 120) {
            int32_t vt[4];
            vt[0] = cur_tok;
            int32_t dt_tok = cur_tok;
            float *hi = d_h_cur, *ho = d_h_next;
            for (int k = 0; k < 3; ++k) {
                dt_tok = eng.mtp_draft_step(dt_tok, hi, ho, mtp_pos + k);
                vt[k + 1] = dt_tok;
                std::swap(hi, ho);
            }
            drafted += 3;
            int pb = eng.pos();
            int32_t tnext[4];
            eng.forward(vt, 4, true, true, true, nullptr, tnext, d_h_trunk);
            int na = 0;
            for (int k = 0; k < 3; ++k) {
                if (tnext[k] == vt[k + 1]) ++na; else break;
            }
            accepted += na;
            emitted += (na + 1);
            ++steps;
            int32_t bonus = tnext[na];
            if (bonus == 248046 || bonus == 248044) bonus = 760;
            eng.rollback_to_snapshot(na, pb + na + 1);
            if (na > 0) eng.mtp_feed_accepted(vt + 1, d_h_trunk, mtp_pos + 1, na, nullptr, nullptr);
            mtp_pos += na + 1;
            HIP_CHECK(hipMemcpy(d_h_cur, d_h_trunk + (size_t)na * 8192, 8192 * 4, hipMemcpyDeviceToDevice));
            cur_tok = bonus;
        }
        double dtm = now_sec() - tm0;
        printf("  MTP (share=%.2f): %d toks in %.3f s = %.2f tok/s (%.2f ms/step, avg %.2f tok/step, accept=%d/%d = %.1f%%)\n",
               mshare, emitted, dtm, emitted / dtm, dtm * 1000.0 / steps, (double)emitted / steps,
               accepted, drafted, 100.0 * accepted / drafted);

        HIP_CHECK(hipFree(d_h_trunk));
        HIP_CHECK(hipFree(d_h_cur));
        HIP_CHECK(hipFree(d_h_next));
    }

    // Also benchmark Prefill (512 tokens)
    printf("\n=== Prefill Benchmark (512 tokens) ===\n");
    eng.reset_state();
    std::vector<int32_t> pp(512);
    for (int i = 0; i < 512; ++i) pp[i] = 760 + (i % 100);
    int32_t pp_out = 0;
    double tp_start = now_sec();
    eng.forward(pp.data(), 512, true, false, false, nullptr, &pp_out);
    double tp_dt = now_sec() - tp_start;
    printf("  Prefill 512 toks: %.3f s = %.1f tok/s\n", tp_dt, 512.0 / tp_dt);

    return 0;
}
