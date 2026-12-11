#include "../src/gguf.hpp"
#include "../src/tokenizer.hpp"
#include <cstdio>
#include <vector>
#include <string>

int main() {
    rq::GGUFFile gguf;
    if (!gguf.load("/home/yank/gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")) {
        fprintf(stderr, "Failed to load GGUF\n");
        return 1;
    }
    rq::Qwen4Tokenizer tok;
    if (!tok.load(gguf)) {
        fprintf(stderr, "Failed to load tokenizer\n");
        return 1;
    }

    std::vector<std::string> tests = {
        "The capital of Japan is",
        "こんにちは、世界！今日は2026年12月8日です。",
        // Regression: 々/〆 are \p{L}, ０-９/〇 are \p{N} (must match the reference pre-tokenizer)
        "時々刻々と変化する。日々の生活。各々の意見。人々が集まる。",
        "時々、人々が集まる２０２６年１２月の街。〇印の〆切は２０２６年１２月１１日。",
        "int main() {\n    for (int i = 0; i < 12345; ++i) printf(\"hello %d\\n\", i);\n    return 0;\n}",
        "<|im_start|>user\nExplain MoE in 3 bullets.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    };

    for (size_t ti = 0; ti < tests.size(); ++ti) {
        auto ids = tok.encode(tests[ti], true);
        std::string back = tok.decode(ids);
        printf("TEST %zu (%zu toks, roundtrip=%s):", ti, ids.size(), back == tests[ti] ? "OK" : "DIFF");
        for (int32_t id : ids) printf(" %d", id);
        printf("\n");
        if (back != tests[ti]) {
            printf("  EXP: [%s]\n  GOT: [%s]\n", tests[ti].c_str(), back.c_str());
        }
    }
    return 0;
}
