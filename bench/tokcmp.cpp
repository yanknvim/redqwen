
#include "tokenizer.hpp"
#include "gguf.hpp"
#include <cstdio>
#include <iostream>
#include <string>
int main(int argc, char** argv) {
    rq::GGUFFile gguf;
    if (!gguf.load(argv[1])) { fprintf(stderr, "load fail\n"); return 1; }
    rq::Qwen4Tokenizer tok;
    if (!tok.load(gguf)) return 1;
    std::string line;
    while (std::getline(std::cin, line)) {
        auto ids = tok.encode(line, false);
        for (size_t i=0;i<ids.size();++i) printf("%s%d", i?",":"", ids[i]);
        printf("\n");
    }
    return 0;
}
