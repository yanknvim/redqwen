
#include "model.hpp"
#include "tokenizer.hpp"
#include <cstdio>
#include <vector>
#include <string>
#include <cstdlib>
#include <cmath>
#include <algorithm>
int main(int argc, char** argv) {
    // argv[1] = text file, argv[2] = ids file (optional; if given, use those ids)
    FILE* f = fopen(argv[1], "rb");
    std::string text; char buf[4096]; size_t n;
    while ((n = fread(buf,1,sizeof(buf),f)) > 0) text.append(buf, n);
    fclose(f);

    rq::EngineOptions opts;
    opts.model_path = "/home/yank/gguf/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    opts.mtp_path = "";
    { const char* c = getenv("MAXCTX"); opts.max_ctx = c ? atoi(c) : 8192; }
    opts.enable_mtp = false;
    opts.enable_hybrid_cpu = true;
    const char* share = getenv("SHARE"); opts.cpu_ram_share = share ? atof(share) : 0.65f;

    rq::GGUFFile gguf;
    if (!gguf.load(opts.model_path)) return 1;
    rq::Qwen4Tokenizer tok;
    if (!tok.load(gguf)) return 1;
    std::vector<int32_t> ids;
    if (argc > 2) {
        FILE* g = fopen(argv[2], "rb");
        int v; while (fscanf(g, "%d", &v) == 1) ids.push_back(v);
        fclose(g);
    } else {
        ids = tok.encode(text, false);
    }
    fprintf(stderr, "n ids = %zu\n", ids.size());

    rq::RedQwenEngine eng;
    if (!eng.init(opts)) return 1;
    const int V = eng.cfg().n_vocab;
    std::vector<float> logits(V);
    int32_t dummy = -1;
    // forward all but last token; we need logits at each position -> do teacher forcing step by step
    // prefill first half, then step
    int N = (int)ids.size();
    double nll = 0.0; int cnt = 0;
    eng.forward(ids.data(), N - 1, true, false, false, logits.data(), &dummy);
    auto logsoftmax_pick = [&](int id) {
        float mx = -1e30f;
        for (int i = 0; i < V; ++i) mx = std::max(mx, logits[i]);
        double sum = 0.0;
        for (int i = 0; i < V; ++i) sum += std::exp((double)(logits[i] - mx));
        return (double)logits[id] - (mx + std::log(sum));
    };
    // position N-2 predicts id[N-1]
    nll += -logsoftmax_pick(ids[N-1]); cnt++;
    printf("last token %d nll %.3f\n", ids[N-1], nll);
    return 0;
}
