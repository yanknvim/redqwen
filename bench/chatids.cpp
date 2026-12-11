
#include "tokenizer.hpp"
#include "gguf.hpp"
#include <cstdio>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    rq::GGUFFile gguf;
    if (!gguf.load(argv[1])) return 1;
    rq::Qwen4Tokenizer tok;
    if (!tok.load(gguf)) return 1;
    std::string text = argv[2];
    bool thinking = argc > 3 ? std::string(argv[3]) != "0" : true;
    std::vector<rq::ChatMessage> msgs{{"user", text, ""}};
    auto ids = tok.format_chat(msgs, thinking);
    for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? " " : "", ids[i]);
    printf("\n");
    return 0;
}
