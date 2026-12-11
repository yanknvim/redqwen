#include "generator.hpp"
#include "model.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static void print_usage(const char* argv0) {
    fprintf(stderr,
        "RedQwen — Specialized HIP (RDNA4) + Zen 5 AVX-512 Inference Engine for Qwen4-35B-A3B\n"
        "\nUsage: %s [options]\n"
        "\nModel & Engine Options:\n"
        "  --model <path>         Path to main GGUF (shard 1)\n"
        "  --mtp <path|self>      Path to MTP blk.40 GGUF, or 'self' for in-file blk.40\n"
        "  --no-mtp               Disable MTP speculative decoding\n"
        "  --ctx <int>            Context length (default: 131072)\n"
        "  --kv-cache <type>      KV cache quantization: q8_0, tq4, tq3 (default: q8_0)\n"
        "  --threads <int>        CPU AVX-512 MoE threads (default: 8)\n"
        "  --draft-max <int>      MTP draft tokens per step (default: 3)\n"
        "  --spec-min-p <float>   MTP confidence threshold for early stop (default: 0.5, 0=off)\n"
        "  --no-prompt-lookup     Disable zero-cost prompt-lookup drafting\n"
        "  --cpu-share <float>    Fraction of RAM MoE experts on CPU during decode (default: 0.65)\n"
        "  --vram-margin <int>    VRAM safety margin in MiB (default: 1024)\n"
        "  --hot-experts <path>   Load/save expert frequency table for optimal VRAM placement\n"
        "  --no-auto-promote      Disable automatic between-request hot-expert VRAM promotion\n"
        "\nServer Options:\n"
        "  --serve                Run OpenAI-compatible HTTP server (default if no --prompt/--chat/--bench)\n"
        "  --host <addr>          Listen host (default: 127.0.0.1)\n"
        "  --port <int>           Listen port (default: 8080)\n"
        "  --alias <name>         Model alias reported by /v1/models (default: qwen4-35b-a3b)\n"
        "\nCLI Generation & Benchmark Options:\n"
        "  --prompt <text>        Run raw completion on prompt\n"
        "  --chat <text>          Run chat completion on user message\n"
        "  --system <text>        Optional system prompt for --chat\n"
        "  --reasoning-effort <v> Reasoning effort: off, low, high, xhigh (default: low)\n"
        "  --reasoning-budget <n> Max thinking tokens before forced </think> (-1=unlimited, 0=off, default: 2048)\n"
        "  --reasoning-budget-message <s> Transition phrase injected before </think> on budget hit\n"
        "  --no-thinking          Alias for --reasoning-effort off\n"
        "  --max-tokens <int>     Max tokens to generate (default: 4096 CLI, 16384 server)\n"
        "  --temp <float>         Sampling temperature (0 = greedy, default: 0.7)\n"
        "  --top-k <int>          Top-K sampling (default: 20)\n"
        "  --top-p <float>        Top-P sampling (default: 0.95)\n"
        "  --min-p <float>        Min-P sampling (default: 0.0)\n"
        "  --repeat-penalty <f>   Repetition penalty (default: 1.0)\n"
        "  --seed <u64>           RNG seed (0 = random)\n"
        "  --bench                Run built-in prefill + decode + MTP benchmark suite\n"
        "  -h, --help             Show this help\n",
        argv0);
}

static double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    rq::EngineOptions eopts;
    eopts.model_path = "/home/yank/gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    eopts.mtp_path   = ""; // empty = prefer in-file blk.40 if present, else fallback to sidecar
    bool mtp_explicit = false;
    eopts.max_ctx    = 131072;
    eopts.cpu_threads = 8;
    eopts.cpu_ram_share = -1.0f; // auto-set based on MTP
    eopts.enable_mtp = true;
    eopts.draft_max  = 3;
    eopts.spec_min_p = 0.5f;
    eopts.enable_prompt_lookup = true;

    rq::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 8080;
    scfg.model_alias = "qwen4-35b-a3b";

    bool mode_serve = false;
    bool mode_bench = false;
    bool auto_promote = true;
    std::string cli_prompt;
    std::string cli_chat;
    std::string cli_system;
    rq::ReasoningEffort reasoning_effort = rq::ReasoningEffort::Low;
    int reasoning_budget = 2048;
    std::string reasoning_budget_message = "\n\nOK, I have enough to answer now.\n";
    int max_tokens = -1;
    rq::SamplingParams sp;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_arg = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing argument for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };

        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--model")          eopts.model_path = need_arg("--model");
        else if (a == "--mtp")            { eopts.mtp_path = need_arg("--mtp"); mtp_explicit = true; }
        else if (a == "--no-mtp")         eopts.enable_mtp = false;
        else if (a == "--ctx")            eopts.max_ctx = std::atoi(need_arg("--ctx").c_str());
        else if (a == "--kv-cache") {
            std::string kv = need_arg("--kv-cache");
            if (!rq::parse_kv_cache_type(kv.c_str(), eopts.kv_cache_type)) {
                fprintf(stderr, "Invalid --kv-cache '%s' (expected: q8_0, tq4, tq3)\n", kv.c_str());
                return 1;
            }
        }
        else if (a == "--threads")        eopts.cpu_threads = std::atoi(need_arg("--threads").c_str());
        else if (a == "--draft-max")      eopts.draft_max = std::atoi(need_arg("--draft-max").c_str());
        else if (a == "--spec-min-p")     eopts.spec_min_p = std::strtof(need_arg("--spec-min-p").c_str(), nullptr);
        else if (a == "--no-prompt-lookup") eopts.enable_prompt_lookup = false;
        else if (a == "--cpu-share")      eopts.cpu_ram_share = std::strtof(need_arg("--cpu-share").c_str(), nullptr);
        else if (a == "--vram-margin")    eopts.vram_margin_mib = std::atoi(need_arg("--vram-margin").c_str());
        else if (a == "--hot-experts")    eopts.hot_experts_file = need_arg("--hot-experts");
        else if (a == "--no-auto-promote") auto_promote = false;
        else if (a == "--serve")          mode_serve = true;
        else if (a == "--host")           scfg.host = need_arg("--host");
        else if (a == "--port")           scfg.port = std::atoi(need_arg("--port").c_str());
        else if (a == "--alias")          scfg.model_alias = need_arg("--alias");
        else if (a == "--prompt")         cli_prompt = need_arg("--prompt");
        else if (a == "--chat")           cli_chat = need_arg("--chat");
        else if (a == "--system")         cli_system = need_arg("--system");
        else if (a == "--reasoning-effort") {
            std::string re = need_arg("--reasoning-effort");
            if (!rq::parse_reasoning_effort(re, reasoning_effort)) {
                fprintf(stderr, "Invalid --reasoning-effort '%s' (expected: off, low, high, xhigh)\n", re.c_str());
                return 1;
            }
        }
        else if (a == "--reasoning-budget")         reasoning_budget = std::atoi(need_arg("--reasoning-budget").c_str());
        else if (a == "--reasoning-budget-message") reasoning_budget_message = need_arg("--reasoning-budget-message");
        else if (a == "--no-thinking")              reasoning_effort = rq::ReasoningEffort::Off;
        else if (a == "--max-tokens")     max_tokens = std::atoi(need_arg("--max-tokens").c_str());
        else if (a == "--temp")           sp.temperature = std::strtof(need_arg("--temp").c_str(), nullptr);
        else if (a == "--top-k")          sp.top_k = std::atoi(need_arg("--top-k").c_str());
        else if (a == "--top-p")          sp.top_p = std::strtof(need_arg("--top-p").c_str(), nullptr);
        else if (a == "--min-p")          sp.min_p = std::strtof(need_arg("--min-p").c_str(), nullptr);
        else if (a == "--repeat-penalty") sp.repeat_penalty = std::strtof(need_arg("--repeat-penalty").c_str(), nullptr);
        else if (a == "--seed")           sp.seed = std::strtoull(need_arg("--seed").c_str(), nullptr, 10);
        else if (a == "--bench")          mode_bench = true;
        else {
            fprintf(stderr, "Unknown option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (reasoning_budget == 0) {
        reasoning_effort = rq::ReasoningEffort::Off;
    }

    if (eopts.enable_mtp && !mtp_explicit) {
        // Prefer in-file blk.40 if present; model.cpp falls back to this sidecar if absent
        eopts.mtp_path = "auto";
    }
    if (eopts.cpu_ram_share < 0.0f) {
        eopts.cpu_ram_share = eopts.enable_mtp ? 0.65f : 0.70f;
    }

    double t_init0 = now_sec();
    rq::RedQwenEngine engine;
    if (!engine.init(eopts)) {
        fprintf(stderr, "[redqwen] Engine initialization failed.\n");
        return 1;
    }
    rq::Qwen4Tokenizer tokenizer;
    if (!tokenizer.load(engine.gguf())) {
        fprintf(stderr, "[redqwen] Tokenizer initialization failed.\n");
        return 1;
    }
    fprintf(stderr, "[redqwen] Total startup time: %.2f s\n", now_sec() - t_init0);

    rq::Generator generator(engine, tokenizer);
    generator.set_auto_promote(auto_promote && eopts.hot_experts_file.empty(), 128, eopts.hot_experts_file);

    // 1. Benchmark mode
    if (mode_bench) {
        printf("\n=== RedQwen Benchmark Suite (ctx=%d, MTP=%s, share=%.2f) ===\n",
               engine.max_ctx(), engine.has_mtp() ? "ON" : "OFF", engine.cpu_ram_share());

        // Profile 1 single token breakdown + Prefill breakdown (run warm after hot-expert promotion below!)

        // Prefill 512 (warmup + measured)
        std::vector<int32_t> pp512(512);
        for (int i = 0; i < 512; ++i) pp512[i] = 760 + (i % 100);
        int32_t tok = 0;
        engine.reset_state();
        engine.forward(pp512.data(), 512, true, false, false, nullptr, &tok); // warmup hipBLASLt
        engine.reset_state();
        double t0 = now_sec();
        engine.forward(pp512.data(), 512, true, false, false, nullptr, &tok);
        double dt_pp512 = now_sec() - t0;
        printf("  Prefill  512 toks (warm)  : %7.1f tok/s (%.3f s)\n", 512.0 / dt_pp512, dt_pp512);

        // Prefill 2560 (tests sparse QSA @ pos > 2048)
        engine.reset_state();
        t0 = now_sec();
        for (int c = 0; c < 5; ++c) engine.forward(pp512.data(), 512, c == 4, false, false, nullptr, &tok);
        double dt_pp2560 = now_sec() - t0;
        printf("  Prefill 2560 toks (QSA)   : %7.1f tok/s (%.3f s)\n", 2560.0 / dt_pp2560, dt_pp2560);

        // Cold decode (no MTP, 128 tokens)
        rq::GenerationRequest greq;
        greq.prompt_tokens = tokenizer.format_chat(
            {{"user", "Write a detailed technical explanation of how Mixture-of-Experts routing works in modern LLMs."}},
            false);
        greq.max_tokens = 128;
        greq.sampling.temperature = 0.0f;
        greq.use_mtp = false;
        greq.parse_thinking = false;

        generator.invalidate_cache();
        auto r_nomtp_cold = generator.generate(greq);
        printf("  Decode NO-MTP (cold, %3d) : %7.2f tok/s (VRAM hit=%.1f%%)\n",
               r_nomtp_cold.completion_tokens,
               r_nomtp_cold.completion_tokens * 1000.0 / r_nomtp_cold.decode_ms,
               engine.get_vram_hit_rate() * 100.0);

        // Cold decode WITH MTP (128 tokens)
        if (engine.has_mtp()) {
            greq.use_mtp = true;
            generator.invalidate_cache();
            auto r_mtp_cold = generator.generate(greq);
            printf("  Decode MTP    (cold, %3d) : %7.2f tok/s (accept=%d/%d = %.1f%%)\n",
                   r_mtp_cold.completion_tokens,
                   r_mtp_cold.completion_tokens * 1000.0 / r_mtp_cold.decode_ms,
                   r_mtp_cold.mtp_accepted, r_mtp_cold.mtp_drafted,
                   r_mtp_cold.mtp_drafted > 0 ? 100.0 * r_mtp_cold.mtp_accepted / r_mtp_cold.mtp_drafted : 0.0);
        }

        // Promote hot experts and re-measure warm!
        double tp0 = now_sec();
        int swaps = engine.promote_hot_experts(4096);
        printf("  Hot-expert promotion      : %d swaps in %.2f s\n", swaps, now_sec() - tp0);
        engine.reset_expert_stats();

        greq.use_mtp = false;
        generator.invalidate_cache();
        auto r_nomtp_warm = generator.generate(greq);
        printf("  Decode NO-MTP (warm, %3d) : %7.2f tok/s (VRAM hit=%.1f%%)\n",
               r_nomtp_warm.completion_tokens,
               r_nomtp_warm.completion_tokens * 1000.0 / r_nomtp_warm.decode_ms,
               engine.get_vram_hit_rate() * 100.0);

        if (engine.has_mtp()) {
            greq.use_mtp = true;
            generator.invalidate_cache();
            auto r_mtp_warm = generator.generate(greq);
            printf("  Decode MTP    (warm, %3d) : %7.2f tok/s (accept=%d/%d = %.1f%%)\n",
                   r_mtp_warm.completion_tokens,
                   r_mtp_warm.completion_tokens * 1000.0 / r_mtp_warm.decode_ms,
                   r_mtp_warm.mtp_accepted, r_mtp_warm.mtp_drafted,
                   r_mtp_warm.mtp_drafted > 0 ? 100.0 * r_mtp_warm.mtp_accepted / r_mtp_warm.mtp_drafted : 0.0);
        }

        if (std::getenv("REDQWEN_PROFILE")) {
            // Warmup + measure B=1 and B=4 using zero-sync HIP Event profiler (warm VRAM experts!)
            engine.profile_single_token(760, 1); // warmup
            engine.profile_single_token(761, 1);
            engine.profile_single_token(762, 4);
        }

        // Warm temp=0.7 sampling benchmark (GPU top-k 64)
        greq.sampling.temperature = 0.7f;
        greq.sampling.seed = 42;
        greq.use_mtp = false;
        generator.invalidate_cache();
        auto r_nomtp_t07 = generator.generate(greq);
        printf("  Decode NO-MTP (t0.7, %3d) : %7.2f tok/s (VRAM hit=%.1f%%)\n",
               r_nomtp_t07.completion_tokens,
               r_nomtp_t07.completion_tokens * 1000.0 / r_nomtp_t07.decode_ms,
               engine.get_vram_hit_rate() * 100.0);

        if (engine.has_mtp()) {
            greq.use_mtp = true;
            generator.invalidate_cache();
            auto r_mtp_t07 = generator.generate(greq);
            printf("  Decode MTP    (t0.7, %3d) : %7.2f tok/s (accept=%d/%d = %.1f%%)\n",
                   r_mtp_t07.completion_tokens,
                   r_mtp_t07.completion_tokens * 1000.0 / r_mtp_t07.decode_ms,
                   r_mtp_t07.mtp_accepted, r_mtp_t07.mtp_drafted,
                   r_mtp_t07.mtp_drafted > 0 ? 100.0 * r_mtp_t07.mtp_accepted / r_mtp_t07.mtp_drafted : 0.0);
        }
        return 0;
    }

    // 2. CLI Prompt / Chat mode
    if (!cli_prompt.empty() || !cli_chat.empty()) {
        rq::GenerationRequest greq;
        greq.max_tokens = (max_tokens > 0) ? max_tokens : 4096;
        greq.sampling = sp;
        greq.use_mtp = eopts.enable_mtp && engine.has_mtp();

        if (!cli_chat.empty()) {
            std::vector<rq::ChatMessage> msgs;
            if (!cli_system.empty()) msgs.push_back({"system", cli_system, ""});
            msgs.push_back({"user", cli_chat, ""});
            greq.prompt_tokens = tokenizer.format_chat(msgs, reasoning_effort);
            greq.parse_thinking = true;
            greq.start_in_thinking = (reasoning_effort != rq::ReasoningEffort::Off);
            greq.reasoning_budget = reasoning_budget;
            greq.reasoning_budget_message = reasoning_budget_message;
        } else {
            greq.prompt_tokens = tokenizer.encode(cli_prompt, true);
            greq.parse_thinking = false;
            greq.start_in_thinking = false;
        }

        bool printed_think_open = false;
        bool printed_think_close = false;
        greq.on_delta = [&](const std::string& content_d, const std::string& reasoning_d) -> bool {
            if (!reasoning_d.empty()) {
                if (!printed_think_open) {
                    fputs("\033[2m<think>\n", stdout);
                    printed_think_open = true;
                }
                fwrite(reasoning_d.data(), 1, reasoning_d.size(), stdout);
            }
            if (!content_d.empty()) {
                if (printed_think_open && !printed_think_close) {
                    fputs("\n</think>\033[0m\n", stdout);
                    printed_think_close = true;
                }
                fwrite(content_d.data(), 1, content_d.size(), stdout);
            }
            return true;
        };

        auto res = generator.generate(greq);
        if (printed_think_open && !printed_think_close) fputs("\n</think>\033[0m", stdout);
        fputs("\n", stdout);

        fprintf(stderr,
                "\n[stats] prompt=%d toks (%.1f ms, %.1f t/s) | gen=%d toks (think=%d%s, %.1f ms, %.2f t/s) | finish=%s",
                res.prompt_tokens, res.prefill_ms,
                res.prefill_ms > 0 ? res.prompt_tokens * 1000.0 / res.prefill_ms : 0.0,
                res.completion_tokens, res.thinking_tokens,
                res.thinking_budget_hit ? "[budget]" : "",
                res.decode_ms,
                res.decode_ms > 0 ? res.completion_tokens * 1000.0 / res.decode_ms : 0.0,
                res.finish_reason.c_str());
        if (res.mtp_drafted > 0) {
            fprintf(stderr, " | MTP accept=%d/%d (%.1f%%)",
                    res.mtp_accepted, res.mtp_drafted,
                    100.0 * res.mtp_accepted / res.mtp_drafted);
        }
        fprintf(stderr, "\n");
        return 0;
    }

    // 3. Default: OpenAI HTTP Server mode
    (void)mode_serve;
    scfg.default_use_mtp = eopts.enable_mtp && engine.has_mtp();
    scfg.default_reasoning_effort = reasoning_effort;
    scfg.default_reasoning_budget = reasoning_budget;
    scfg.default_reasoning_budget_message = reasoning_budget_message;
    scfg.default_max_tokens = (max_tokens > 0) ? max_tokens : 16384;

    rq::HttpServer server(engine, tokenizer, generator, scfg);
    return server.run() ? 0 : 1;
}
