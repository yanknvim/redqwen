
#include "model.hpp"
#include "tokenizer.hpp"
#include <cstdio>
#include <vector>
#include <string>
#include <cstdlib>
int main(int argc, char** argv) {
    // argv[1] = prompt file, argv[2] = n tokens
    FILE* f = fopen(argv[1], "rb");
    std::string prompt; char buf[4096]; size_t n;
    while ((n = fread(buf,1,sizeof(buf),f)) > 0) prompt.append(buf, n);
    fclose(f);
    int N = argc > 2 ? atoi(argv[2]) : 80;

    rq::EngineOptions opts;
    opts.model_path = "/home/yank/gguf/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    opts.mtp_path = "";
    { const char* c = getenv("MAXCTX"); opts.max_ctx = c ? atoi(c) : 8192; }
    opts.enable_mtp = false;
    opts.enable_hybrid_cpu = true;
    const char* share = getenv("SHARE");
    opts.cpu_ram_share = share ? atof(share) : -1.0f;

    rq::GGUFFile gguf;
    if (!gguf.load(opts.model_path)) { fprintf(stderr,"gguf fail\n"); return 1; }
    rq::Qwen4Tokenizer tok;
    if (!tok.load(gguf)) return 1;
    auto ids = tok.encode(prompt, false);
    fprintf(stderr, "prompt tokens: %zu\n", ids.size());

    rq::RedQwenEngine eng;
    if (!eng.init(opts)) return 1;
    int32_t next = -1;
    eng.forward(ids.data(), (int)ids.size(), true, false, false, nullptr, &next);
    std::vector<int32_t> out;
    for (int i = 0; i < N; ++i) {
        out.push_back(next);
        printf("%d\n", next);
        fflush(stdout);
        if (next == 248046 || next == 248044) break;
        eng.forward(&next, 1, true, false, false, nullptr, &next);
    }
    fprintf(stderr, "decoded text: %s\n", tok.decode(out).c_str());
    return 0;
}
