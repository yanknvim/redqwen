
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
    int N = (int)ids.size();
    fprintf(stderr, "n ids = %d\n", N);

    rq::RedQwenEngine eng;
    if (!eng.init(opts)) return 1;
    const int V = eng.cfg().n_vocab;
    std::vector<float> logits(V);
    int32_t dummy;
    // prefill first token
    eng.forward(ids.data(), 1, true, false, false, logits.data(), &dummy);
    double total = 0.0; int cnt = 0; double worst = 0; int worst_i = -1;
    for (int i = 1; i < N; ++i) {
        float mx = -1e30f;
        for (int k = 0; k < V; ++k) mx = std::max(mx, logits[k]);
        double sum = 0.0;
        for (int k = 0; k < V; ++k) sum += std::exp((double)(logits[k] - mx));
        double lse = mx + std::log(sum);
        double lp = (double)logits[ids[i]] - lse;
        total += -lp; cnt++;
        if (-lp > worst) { worst = -lp; worst_i = i; }
        if (getenv("VERBOSE")) printf("  pos %d tok %d '%s' nll %.3f\n", i, ids[i], tok.decode_token(ids[i]).c_str(), -lp);
        if (i + 1 < N) {
            eng.forward(&ids[i], 1, true, false, false, logits.data(), &dummy);
        }
    }
    printf("RESULT tokens=%d total_nll=%.2f mean_nll=%.4f ppl=%.2f worst=%.2f at %d\n",
           cnt, total, total/cnt, std::exp(total/cnt), worst, worst_i);
    return 0;
}
