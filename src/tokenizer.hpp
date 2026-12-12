#pragma once

#include "gguf.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rq {

enum class ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
};

// Canonical Qwen4 chat_template string: "off", "low", "high", "xhigh"
const char* reasoning_effort_to_string(ReasoningEffort effort);

// Parse reasoning effort string (case-insensitive). Returns false if unrecognized.
bool parse_reasoning_effort(const std::string& s, ReasoningEffort& out);

struct ToolCall {
    std::string id;
    std::string name;
    // Ordered (param_name, rendered_value_string) pairs for Qwen4 <parameter=...> serialization
    std::vector<std::pair<std::string, std::string>> params;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;
    // Optional verbatim token sequences cached from prior generations by this server
    // (exact tokens after "<|im_start|>assistant\n" and before "<|im_end|>") to preserve
    // bit-exact KV/SSM prefix cache across multi-turn tool calls (edit/write/etc.).
    std::vector<int32_t> raw_assistant_tokens;
    std::vector<int32_t> raw_assistant_tokens_no_reasoning;
};

class Qwen4Tokenizer {
public:
    bool load(const GGUFFile& gguf);

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    // Exact Qwen4 ChatML formatting returning token IDs directly (anti-injection: special tokens only at boundaries!)
    std::vector<int32_t> format_chat(const std::vector<ChatMessage>& msgs,
                                     ReasoningEffort effort = ReasoningEffort::Low,
                                     const std::vector<std::string>& tools_json = {}) const;
    std::vector<int32_t> format_chat(const std::vector<ChatMessage>& msgs, bool enable_thinking) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    int32_t tool_call_start_id() const { return tool_call_start_id_; }
    int32_t tool_call_end_id() const { return tool_call_end_id_; }
    bool is_stop_token(int32_t id) const { return id == eos_id_ || id == pad_id_ || id == im_end_id_; }
    int vocab_size() const { return (int)id_to_token_.size(); }

private:
    void init_byte_tables();
    void encode_ordinary(const std::string& text, std::vector<int32_t>& out) const;
    void bpe_piece(const std::string& raw_bytes, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_token_;     // raw GGUF BPE string
    std::vector<std::string> id_to_bytes_;     // decoded UTF-8 bytes for fast decode_token()
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_; // "tokA tokB" -> rank
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    int32_t eos_id_ = 248046;
    int32_t pad_id_ = 248044;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_ = 248046;
    int32_t think_start_id_ = 248068;
    int32_t think_end_id_ = 248069;
    int32_t tool_call_start_id_ = 248058;
    int32_t tool_call_end_id_ = 248059;
};

} // namespace rq
