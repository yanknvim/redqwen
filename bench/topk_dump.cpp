
#include "model.hpp"
#include "tokenizer.hpp"
#include <cstdio>
#include <vector>
#include <string>
#include <cstdlib>
#include <cmath>
#include <algorithm>
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "rb");
    std::string prompt; char buf[4096]; size_t n;
    while ((n = fread(buf,1,sizeof(buf),f)) > 0) prompt.append(buf, n);
    fclose(f);
    int N = argc > 2 ? atoi(argv[2]) : 20;

    rq::EngineOptions opts;
    opts.model_path = "/home/yank/gguf/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    opts.mtp_path = "";
    { const char* c = getenv("MAXCTX"); opts.max_ctx = c ? atoi(c) : 8192; }
    opts.enable_mtp = false;
    opts.enable_hybrid_cpu = true;
    const char* share = getenv("SHARE"); opts.cpu_ram_share = share ? atof(share) : -1.0f;

    rq::GGUFFile gguf;
    if (!gguf.load(opts.model_path)) { fprintf(stderr,"gguf fail\n"); return 1; }
    rq::Qwen4Tokenizer tok;
    if (!tok.load(gguf)) return 1;
    auto ids = tok.encode(prompt, false);
    fprintf(stderr, "prompt tokens: %zu\n", ids.size());

    rq::RedQwenEngine eng;
    if (!eng.init(opts)) return 1;
    const int V = eng.cfg().n_vocab;
    std::vector<float> logits(V);
    int32_t next = -1;
    eng.forward(ids.data(), (int)ids.size(), true, false, false, logits.data(), &next);
    for (int step = 0; step < N; ++step) {
        // log-softmax stable
        float mx = -1e30f;
        for (int i = 0; i < V; ++i) mx = std::max(mx, logits[i]);
        double sum = 0.0;
        for (int i = 0; i < V; ++i) sum += std::exp((double)(logits[i] - mx));
        double lse = mx + std::log(sum);
        std::vector<int> idx(V);
        for (int i = 0; i < V; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin()+5, idx.end(), [&](int a, int b){ return logits[a] > logits[b]; });
        printf("STEP %d argmax=%d", step, next);
        for (int k = 0; k < 5; ++k) {
            int id = idx[k];
            printf(" | %d:%s:%.3f", id, tok.decode_token(id).c_str(), (double)(logits[id]-lse));
        }
        printf("\n");
        fflush(stdout);
        eng.forward(&next, 1, true, false, false, logits.data(), &next);
    }
    return 0;
}
