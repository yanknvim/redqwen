#pragma once

#include "generator.hpp"
#include "tokenizer.hpp"
#include <atomic>
#include <mutex>
#include <string>

namespace rq {

struct ServerConfig {
    std::string     host = "127.0.0.1";
    int             port = 8080;
    std::string     model_alias = "qwen4-35b-a3b";
    bool            default_use_mtp = true;
    ReasoningEffort default_reasoning_effort = ReasoningEffort::Low;
    int             default_reasoning_budget = 2048; // < 0: unlimited, 0: off, > 0: max thinking tokens
    std::string     default_reasoning_budget_message = "\n\nOK, I have enough to answer now.\n";
    int             default_max_tokens = 16384;
};

class HttpServer {
public:
    HttpServer(RedQwenEngine& engine, const Qwen4Tokenizer& tokenizer, Generator& generator,
               const ServerConfig& cfg);
    ~HttpServer();

    // Blocking serve loop; returns on stop() or SIGINT/SIGTERM
    bool run();
    void stop();

private:
    void handle_client(int client_fd);

    RedQwenEngine&        engine_;
    const Qwen4Tokenizer& tokenizer_;
    Generator&            generator_;
    ServerConfig          cfg_;

    std::mutex            gen_mu_;
    std::atomic<bool>     stop_{false};
    int                   listen_fd_ = -1;
    std::atomic<uint64_t> req_counter_{0};
};

} // namespace rq
