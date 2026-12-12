#pragma once

#include "generator.hpp"
#include "tokenizer.hpp"
#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace rq {

struct CachedAssistantTurn {
    std::vector<std::string> tool_call_ids;
    std::vector<std::string> tool_call_names;
    std::vector<std::string> tool_call_args_canonical;
    std::string content_trimmed;
    std::string reasoning_trimmed;
    std::vector<int32_t> raw_tokens;
    std::vector<int32_t> raw_tokens_no_reasoning;
};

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
    void resolve_cached_assistant_turn(ChatMessage& cm,
                                       const std::vector<std::string>& incoming_args_canonical);
    void record_cached_assistant_turn(ReasoningEffort effort,
                                      const GenerationResult& res,
                                      const std::string& visible_content,
                                      const std::vector<std::string>& tc_ids,
                                      const std::vector<std::string>& tc_names,
                                      const std::vector<std::string>& tc_args_json);

    RedQwenEngine&        engine_;
    const Qwen4Tokenizer& tokenizer_;
    Generator&            generator_;
    ServerConfig          cfg_;

    std::mutex                      gen_mu_;
    std::mutex                      turn_cache_mu_;
    std::deque<CachedAssistantTurn> turn_cache_;
    static constexpr size_t         kMaxCachedTurns = 256;
    std::atomic<bool>               stop_{false};
    int                             listen_fd_ = -1;
    std::atomic<uint64_t>           req_counter_{0};
};

} // namespace rq
