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
    opts.cpu_ram_share = 0.65f;

    rq::RedQwenEngine eng;
    double t0 = now_sec();
    if (!eng.init(opts)) return 1;
    printf("Load time: %.2f s\n", now_sec() - t0);

    std::vector<int32_t> pp(512);
    for (int i = 0; i < 512; ++i) pp[i] = 760 + (i % 100);
    int32_t out = 0;

    for (int run = 0; run < 2; ++run) {
        eng.reset_state();
        double ts = now_sec();
        eng.forward(pp.data(), 512, true, false, false, nullptr, &out);
        double dt = now_sec() - ts;
        printf("Prefill 512 (run %d): %.3f s = %.1f tok/s (argmax=%d)\n", run, dt, 512.0 / dt, out);
    }

    // Also test 2048+ token prefill (exercises sparse QSA indexer topk-512!)
    eng.reset_state();
    double ts2 = now_sec();
    for (int c = 0; c < 5; ++c) {
        eng.forward(pp.data(), 512, c == 4, false, false, nullptr, &out);
    }
    double dt2 = now_sec() - ts2;
    printf("Prefill 2560 (sparse QSA @ pos>2048): %.3f s = %.1f tok/s (argmax=%d)\n", dt2, 2560.0 / dt2, out);

    // Decode 8 tokens at pos=2560 (verifies sparse QSA decode + HIP Graph pool bucket!)
    double td0 = now_sec();
    int32_t tok = out;
    for (int i = 0; i < 8; ++i) {
        eng.forward(&tok, 1, true, false, false, nullptr, &tok);
    }
    double dtd = now_sec() - td0;
    printf("Decode 8 toks @ pos=2560: %.3f s = %.1f tok/s (last tok=%d)\n", dtd, 8.0 / dtd, tok);

    return 0;
}
