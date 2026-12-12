#include "server.hpp"
#include "json.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace rq {

static std::atomic<HttpServer*> g_active_server{nullptr};

static void sig_handler(int) {
    if (auto* srv = g_active_server.load(std::memory_order_acquire)) {
        srv->stop();
    }
}

static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

static void send_json_response(int fd, int status, const char* status_text, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

static void send_error(int fd, int status, const char* status_text, const std::string& msg) {
    Json err = Json::object();
    Json inner = Json::object();
    inner["message"] = msg;
    inner["type"] = "invalid_request_error";
    err["error"] = inner;
    send_json_response(fd, status, status_text, err.dump());
}

static std::string to_lower_ascii(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

static std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

// func_name -> (param_name -> JSON schema type string, e.g. "string", "integer", "number", "boolean", "array", "object")
using ToolSchemaMap = std::map<std::string, std::map<std::string, std::string>>;

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

static Json coerce_tool_param(const std::string& raw, const std::string& schema_type) {
    if (schema_type == "string") {
        return Json(raw);
    }
    std::string trimmed = trim_ascii(raw);
    if (!trimmed.empty()) {
        Json parsed;
        if (Json::parse_strict(trimmed, parsed)) {
            if (schema_type == "integer" || schema_type == "number") {
                if (parsed.is_num()) return parsed;
            } else if (schema_type == "boolean") {
                if (parsed.is_bool()) return parsed;
            } else if (schema_type == "array") {
                if (parsed.is_arr()) return parsed;
            } else if (schema_type == "object") {
                if (parsed.is_obj()) return parsed;
            } else if (schema_type.empty()) {
                // Unknown schema type: keep structured/typed JSON primitives as JSON, plain strings as raw
                if (!parsed.is_str()) return parsed;
            }
        }
    }
    return Json(raw);
}

// Parse inner body of <tool_call>...</tool_call>:
// Primary Qwen4 format:
//   <function=NAME>
//   <parameter=KEY>
//   VALUE
//   </parameter>
//   </function>
// Fallback JSON format:
//   {"name": "NAME", "arguments": {...}}
static bool parse_qwen4_tool_call(const std::string& inner,
                                  const ToolSchemaMap& schemas,
                                  ParsedToolCall& out) {
    static const std::string kFnOpen  = "<function=";
    static const std::string kFnClose = "</function>";
    static const std::string kPmOpen  = "<parameter=";
    static const std::string kPmClose = "</parameter>";

    size_t fn_pos = inner.find(kFnOpen);
    if (fn_pos != std::string::npos) {
        size_t fn_gt = inner.find('>', fn_pos + kFnOpen.size());
        if (fn_gt == std::string::npos) return false;
        std::string func_name = trim_ascii(inner.substr(fn_pos + kFnOpen.size(), fn_gt - (fn_pos + kFnOpen.size())));
        if (func_name.empty()) return false;

        size_t fn_end = inner.find(kFnClose, fn_gt + 1);
        if (fn_end == std::string::npos) fn_end = inner.size();

        const std::map<std::string, std::string>* pmap = nullptr;
        auto sit = schemas.find(func_name);
        if (sit != schemas.end()) pmap = &sit->second;

        Json args = Json::object();
        size_t cur = fn_gt + 1;
        while (cur < fn_end) {
            size_t p_pos = inner.find(kPmOpen, cur);
            if (p_pos == std::string::npos || p_pos >= fn_end) break;
            size_t p_gt = inner.find('>', p_pos + kPmOpen.size());
            if (p_gt == std::string::npos || p_gt >= fn_end) break;
            std::string p_name = trim_ascii(inner.substr(p_pos + kPmOpen.size(), p_gt - (p_pos + kPmOpen.size())));

            size_t val_start = p_gt + 1;
            size_t p_end = inner.find(kPmClose, val_start);
            if (p_end == std::string::npos || p_end > fn_end) break;

            // Strip at most ONE leading newline right after <parameter=...> and ONE trailing newline before </parameter>
            // (preserving all internal whitespace and code indentation!)
            size_t vs = val_start;
            size_t ve = p_end;
            if (vs < ve && inner[vs] == '\r') ++vs;
            if (vs < ve && inner[vs] == '\n') ++vs;
            if (ve > vs && inner[ve - 1] == '\n') --ve;
            if (ve > vs && inner[ve - 1] == '\r') --ve;

            std::string raw_val = inner.substr(vs, ve - vs);
            std::string stype;
            if (pmap) {
                auto pit = pmap->find(p_name);
                if (pit != pmap->end()) stype = pit->second;
            }
            if (!p_name.empty()) {
                args[p_name] = coerce_tool_param(raw_val, stype);
            }
            cur = p_end + kPmClose.size();
        }

        out.name = std::move(func_name);
        out.arguments_json = args.dump();
        return true;
    }

    // Fallback: JSON tool call {"name": "...", "arguments": {...}}
    Json j;
    if (Json::parse_strict(trim_ascii(inner), j) && j.is_obj() && j.has("name") && j.get("name").is_str()) {
        out.name = j.get("name").as_str();
        if (j.has("arguments")) {
            const auto& a = j.get("arguments");
            if (a.is_str()) out.arguments_json = a.as_str();
            else if (a.is_obj()) out.arguments_json = a.dump();
            else out.arguments_json = "{}";
        } else {
            out.arguments_json = "{}";
        }
        return !out.name.empty();
    }
    return false;
}

// Length of longest suffix of `s` that is a non-empty strict prefix of `tag`
static size_t partial_tag_suffix_len(const std::string& s, const std::string& tag) {
    size_t max_k = std::min(s.size(), tag.size() - 1);
    for (size_t k = max_k; k >= 1; --k) {
        if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
    }
    return 0;
}

struct StreamToolParser {
    const ToolSchemaMap& schemas;
    uint64_t rid = 0;
    std::string buf;
    bool in_call = false;
    std::vector<ParsedToolCall> calls;

    static constexpr const char* kOpen  = "<tool_call>";
    static constexpr const char* kClose = "</tool_call>";

    template <typename EmitText, typename EmitCall>
    bool feed(const std::string& chunk, EmitText&& on_text, EmitCall&& on_call) {
        static const std::string open_tag(kOpen);
        static const std::string close_tag(kClose);
        buf += chunk;
        while (!buf.empty()) {
            if (!in_call) {
                size_t pos = buf.find(open_tag);
                if (pos != std::string::npos) {
                    if (pos > 0) {
                        std::string pre = buf.substr(0, pos);
                        // Avoid emitting stray whitespace between consecutive tool calls
                        if (calls.empty() || !trim_ascii(pre).empty()) {
                            if (!on_text(pre)) return false;
                        }
                    }
                    buf.erase(0, pos + open_tag.size());
                    in_call = true;
                    continue;
                }
                size_t hold = partial_tag_suffix_len(buf, open_tag);
                size_t emit_len = buf.size() - hold;
                if (emit_len > 0) {
                    std::string pre = buf.substr(0, emit_len);
                    buf.erase(0, emit_len);
                    if (calls.empty() || !trim_ascii(pre).empty()) {
                        if (!on_text(pre)) return false;
                    }
                }
                break;
            } else {
                size_t pos = buf.find(close_tag);
                if (pos != std::string::npos) {
                    std::string inner = buf.substr(0, pos);
                    buf.erase(0, pos + close_tag.size());
                    in_call = false;
                    ParsedToolCall tc;
                    if (parse_qwen4_tool_call(inner, schemas, tc)) {
                        int idx = (int)calls.size();
                        tc.id = "call_rq_" + std::to_string(rid) + "_" + std::to_string(idx);
                        calls.push_back(tc);
                        if (!on_call(idx, tc)) return false;
                    } else {
                        if (!on_text(open_tag + inner + close_tag)) return false;
                    }
                    continue;
                }
                break;
            }
        }
        return true;
    }

    template <typename EmitText, typename EmitCall>
    bool finish(EmitText&& on_text, EmitCall&& on_call) {
        static const std::string open_tag(kOpen);
        if (!in_call) {
            if (!buf.empty()) {
                if (calls.empty() || !trim_ascii(buf).empty()) {
                    if (!on_text(buf)) return false;
                }
                buf.clear();
            }
        } else {
            // Unclosed <tool_call>: try parsing if </function> already closed before stop/length
            ParsedToolCall tc;
            if (buf.find("</function>") != std::string::npos && parse_qwen4_tool_call(buf, schemas, tc)) {
                int idx = (int)calls.size();
                tc.id = "call_rq_" + std::to_string(rid) + "_" + std::to_string(idx);
                calls.push_back(tc);
                if (!on_call(idx, tc)) return false;
            } else {
                if (!on_text(open_tag + buf)) return false;
            }
            buf.clear();
            in_call = false;
        }
        return true;
    }
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

static bool read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > 1024 * 1024) return false; // 1 MiB header limit
    }

    std::string header_part = buf.substr(0, header_end);
    std::string body_part   = buf.substr(header_end + 4);

    std::istringstream iss(header_part);
    std::string line;
    if (!std::getline(iss, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream ls(line);
        std::string version;
        if (!(ls >> req.method >> req.path >> version)) return false;
        // Strip query string from path
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path.resize(q);
    }

    size_t content_length = 0;
    bool chunked = false;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower_ascii(line.substr(0, colon));
        std::string v = line.substr(colon + 1);
        size_t s = 0;
        while (s < v.size() && (v[s] == ' ' || v[s] == '\t')) ++s;
        v = v.substr(s);
        req.headers[k] = v;
        if (k == "content-length") content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
        if (k == "transfer-encoding" && to_lower_ascii(v).find("chunked") != std::string::npos) chunked = true;
    }

    if (chunked) {
        // Basic chunked request body decoding
        std::string raw = std::move(body_part);
        while (true) {
            size_t crlf = raw.find("\r\n");
            while (crlf == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t)n);
                crlf = raw.find("\r\n");
            }
            size_t chunk_sz = (size_t)std::strtoull(raw.substr(0, crlf).c_str(), nullptr, 16);
            raw.erase(0, crlf + 2);
            if (chunk_sz == 0) break;
            while (raw.size() < chunk_sz + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t)n);
            }
            req.body.append(raw, 0, chunk_sz);
            raw.erase(0, chunk_sz + 2);
        }
        return true;
    }

    if (content_length > 64ULL * 1024 * 1024) return false; // 64 MiB body limit
    req.body = std::move(body_part);
    while (req.body.size() < content_length) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        req.body.append(tmp, (size_t)n);
    }
    if (req.body.size() > content_length) req.body.resize(content_length);
    return true;
}

static void parse_common_sampling(const Json& j, GenerationRequest& req, int default_max_tokens) {
    req.max_tokens = default_max_tokens;
    if (j.has("max_tokens") && j.get("max_tokens").is_num())
        req.max_tokens = std::max(1, j.get("max_tokens").as_int(default_max_tokens));
    if (j.has("max_completion_tokens") && j.get("max_completion_tokens").is_num())
        req.max_tokens = std::max(1, j.get("max_completion_tokens").as_int(default_max_tokens));

    if (j.has("temperature") && j.get("temperature").is_num())
        req.sampling.temperature = (float)j.get("temperature").as_num(0.7);
    if (j.has("top_p") && j.get("top_p").is_num())
        req.sampling.top_p = (float)j.get("top_p").as_num(0.95);
    if (j.has("top_k") && j.get("top_k").is_num())
        req.sampling.top_k = j.get("top_k").as_int(20);
    if (j.has("min_p") && j.get("min_p").is_num())
        req.sampling.min_p = (float)j.get("min_p").as_num(0.0);
    if (j.has("repeat_penalty") && j.get("repeat_penalty").is_num())
        req.sampling.repeat_penalty = (float)j.get("repeat_penalty").as_num(1.0);
    if (j.has("presence_penalty") && j.get("presence_penalty").is_num())
        req.sampling.presence_penalty = (float)j.get("presence_penalty").as_num(0.0);
    if (j.has("frequency_penalty") && j.get("frequency_penalty").is_num())
        req.sampling.frequency_penalty = (float)j.get("frequency_penalty").as_num(0.0);
    if (j.has("seed") && j.get("seed").is_num())
        req.sampling.seed = (uint64_t)j.get("seed").as_num(0);

    if (j.has("stop")) {
        const auto& st = j.get("stop");
        if (st.is_str() && !st.as_str().empty()) req.stop_strings.push_back(st.as_str());
        else if (st.is_arr()) {
            for (const auto& item : st.aval) {
                if (item.is_str() && !item.as_str().empty()) req.stop_strings.push_back(item.as_str());
            }
        }
    }
}

static Json build_timings_json(const GenerationResult& res) {
    Json t = Json::object();
    t["prompt_n"] = res.prompt_tokens;
    t["cached_prompt_n"] = res.cached_prompt_tokens;
    t["prompt_ms"] = res.prefill_ms;
    int uncached = std::max(0, res.prompt_tokens - res.cached_prompt_tokens);
    t["prompt_per_second"] = (res.prefill_ms > 0.0 && uncached > 0) ? (uncached * 1000.0 / res.prefill_ms) : 0.0;
    t["predicted_n"] = res.completion_tokens;
    t["thinking_n"] = res.thinking_tokens;
    t["thinking_budget_hit"] = res.thinking_budget_hit;
    t["predicted_ms"] = res.decode_ms;
    t["predicted_per_second"] = (res.decode_ms > 0.0 && res.completion_tokens > 0)
                                ? (res.completion_tokens * 1000.0 / res.decode_ms) : 0.0;
    if (res.mtp_drafted > 0) {
        t["mtp_drafted"] = res.mtp_drafted;
        t["mtp_accepted"] = res.mtp_accepted;
        t["mtp_accept_rate"] = (double)res.mtp_accepted / (double)res.mtp_drafted;
    }
    return t;
}

static Json build_usage_json(const GenerationResult& res) {
    Json u = Json::object();
    u["prompt_tokens"] = res.prompt_tokens;
    u["completion_tokens"] = res.completion_tokens;
    u["total_tokens"] = res.prompt_tokens + res.completion_tokens;
    if (res.cached_prompt_tokens > 0) {
        Json details = Json::object();
        details["cached_tokens"] = res.cached_prompt_tokens;
        u["prompt_tokens_details"] = details;
    }
    if (res.thinking_tokens > 0) {
        Json cdetails = Json::object();
        cdetails["reasoning_tokens"] = res.thinking_tokens;
        u["completion_tokens_details"] = cdetails;
    }
    return u;
}

HttpServer::HttpServer(RedQwenEngine& engine, const Qwen4Tokenizer& tokenizer, Generator& generator,
                       const ServerConfig& cfg)
    : engine_(engine), tokenizer_(tokenizer), generator_(generator), cfg_(cfg) {}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::stop() {
    stop_.store(true, std::memory_order_release);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

bool HttpServer::run() {
    std::signal(SIGPIPE, SIG_IGN);
    g_active_server.store(this, std::memory_order_release);
    std::signal(SIGINT,  sig_handler);
    std::signal(SIGTERM, sig_handler);

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        fprintf(stderr, "[server] socket() failed: %s\n", std::strerror(errno));
        return false;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)cfg_.port);
    if (cfg_.host == "0.0.0.0" || cfg_.host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        fprintf(stderr, "[server] Invalid host address: %s\n", cfg_.host.c_str());
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        fprintf(stderr, "[server] bind(%s:%d) failed: %s\n", cfg_.host.c_str(), cfg_.port, std::strerror(errno));
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 64) < 0) {
        fprintf(stderr, "[server] listen() failed: %s\n", std::strerror(errno));
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    fprintf(stderr, "[server] RedQwen OpenAI server listening on http://%s:%d (model=%s, ctx=%d, MTP=%s, reasoning_effort=%s, reasoning_budget=%d, default_max_tokens=%d)\n",
            cfg_.host.c_str(), cfg_.port, cfg_.model_alias.c_str(),
            engine_.max_ctx(), (cfg_.default_use_mtp && engine_.has_mtp()) ? "ON" : "OFF",
            reasoning_effort_to_string(cfg_.default_reasoning_effort),
            cfg_.default_reasoning_budget, cfg_.default_max_tokens);

    while (!stop_.load(std::memory_order_acquire)) {
        sockaddr_in cli{};
        socklen_t clilen = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clilen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (stop_.load(std::memory_order_acquire)) break;
            continue;
        }
        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        std::thread(&HttpServer::handle_client, this, cfd).detach();
    }

    g_active_server.store(nullptr, std::memory_order_release);
    fprintf(stderr, "[server] Shutdown complete.\n");
    return true;
}

static std::string canonicalize_json_str(const std::string& s) {
    std::string trimmed = trim_ascii(s);
    if (trimmed.empty()) return "{}";
    Json j;
    if (Json::parse(trimmed, j)) return j.dump();
    return trimmed;
}

void HttpServer::resolve_cached_assistant_turn(ChatMessage& cm,
                                               const std::vector<std::string>& incoming_args_canonical) {
    if (cm.role != "assistant") return;
    std::string in_content = trim_ascii(cm.content);
    std::string in_reason  = trim_ascii(cm.reasoning_content);

    std::lock_guard<std::mutex> lk(turn_cache_mu_);
    for (auto it = turn_cache_.rbegin(); it != turn_cache_.rend(); ++it) {
        const auto& e = *it;
        if (!cm.tool_calls.empty()) {
            if (e.tool_call_ids.size() != cm.tool_calls.size()) continue;
            bool ok = true;
            for (size_t k = 0; k < cm.tool_calls.size(); ++k) {
                if (e.tool_call_ids[k] != cm.tool_calls[k].id ||
                    e.tool_call_names[k] != cm.tool_calls[k].name ||
                    e.tool_call_args_canonical[k] != incoming_args_canonical[k]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            if (e.content_trimmed != in_content) continue;
            if (in_reason != e.reasoning_trimmed && !in_reason.empty()) continue;
            cm.raw_assistant_tokens = e.raw_tokens;
            cm.raw_assistant_tokens_no_reasoning = e.raw_tokens_no_reasoning;
            return;
        } else {
            if (!e.tool_call_ids.empty()) continue;
            if (in_content.empty() || e.content_trimmed != in_content) continue;
            if (in_reason == e.reasoning_trimmed) {
                cm.raw_assistant_tokens = e.raw_tokens;
                cm.raw_assistant_tokens_no_reasoning = e.raw_tokens_no_reasoning;
                return;
            }
            if (in_reason.empty()) {
                cm.raw_assistant_tokens_no_reasoning = e.raw_tokens_no_reasoning;
                return;
            }
        }
    }
}

void HttpServer::record_cached_assistant_turn(ReasoningEffort effort,
                                              const GenerationResult& res,
                                              const std::string& visible_content,
                                              const std::vector<std::string>& tc_ids,
                                              const std::vector<std::string>& tc_names,
                                              const std::vector<std::string>& tc_args_json) {
    if (res.finish_reason == "abort" || res.generated_tokens.empty()) return;

    CachedAssistantTurn e;
    e.tool_call_ids = tc_ids;
    e.tool_call_names = tc_names;
    e.tool_call_args_canonical.reserve(tc_args_json.size());
    for (const auto& a : tc_args_json) {
        e.tool_call_args_canonical.push_back(canonicalize_json_str(a));
    }
    e.content_trimmed = trim_ascii(visible_content);
    e.reasoning_trimmed = trim_ascii(res.reasoning_content);

    e.raw_tokens.reserve(res.generated_tokens.size() + 2);
    e.raw_tokens.push_back(tokenizer_.think_start_id());
    if (effort == ReasoningEffort::Off) {
        e.raw_tokens.push_back(tokenizer_.think_end_id());
    }
    e.raw_tokens.insert(e.raw_tokens.end(), res.generated_tokens.begin(), res.generated_tokens.end());

    // Build reasoning-stripped variant (<think></think> + tokens after </think>) for turns before last_user
    for (size_t i = 1; i < e.raw_tokens.size(); ++i) {
        if (e.raw_tokens[i] == tokenizer_.think_end_id()) {
            e.raw_tokens_no_reasoning.reserve(2 + (e.raw_tokens.size() - (i + 1)));
            e.raw_tokens_no_reasoning.push_back(tokenizer_.think_start_id());
            e.raw_tokens_no_reasoning.push_back(tokenizer_.think_end_id());
            e.raw_tokens_no_reasoning.insert(e.raw_tokens_no_reasoning.end(),
                                             e.raw_tokens.begin() + (ptrdiff_t)(i + 1),
                                             e.raw_tokens.end());
            break;
        }
    }

    std::lock_guard<std::mutex> lk(turn_cache_mu_);
    turn_cache_.push_back(std::move(e));
    while (turn_cache_.size() > kMaxCachedTurns) {
        turn_cache_.pop_front();
    }
}

void HttpServer::handle_client(int fd) {
    struct FdGuard { int f; ~FdGuard() { if (f >= 0) ::close(f); } } guard{fd};

    HttpRequest req;
    if (!read_http_request(fd, req)) return;

    if (req.method == "OPTIONS") {
        std::string resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Connection: close\r\n\r\n";
        send_str(fd, resp);
        return;
    }

    // GET /health
    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
        Json j = Json::object();
        j["status"] = "ok";
        j["engine"] = "redqwen";
        j["model"]  = cfg_.model_alias;
        j["ctx"]    = engine_.max_ctx();
        j["mtp"]    = cfg_.default_use_mtp && engine_.has_mtp();
        j["reasoning_effort"] = reasoning_effort_to_string(cfg_.default_reasoning_effort);
        j["reasoning_budget"] = cfg_.default_reasoning_budget;
        j["vram_expert_ratio"] = engine_.vram_expert_ratio();
        send_json_response(fd, 200, "OK", j.dump());
        return;
    }

    // GET /v1/models
    if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
        Json m = Json::object();
        m["id"] = cfg_.model_alias;
        m["object"] = "model";
        m["created"] = (int64_t)std::time(nullptr);
        m["owned_by"] = "redqwen";
        Json data = Json::array();
        data.push(m);
        Json out = Json::object();
        out["object"] = "list";
        out["data"] = data;
        send_json_response(fd, 200, "OK", out.dump());
        return;
    }

    // POST /v1/chat/completions or /v1/completions
    if (req.method == "POST" &&
        (req.path == "/v1/chat/completions" || req.path == "/chat/completions" ||
         req.path == "/v1/completions"      || req.path == "/completions")) {
        bool is_chat = (req.path.find("chat") != std::string::npos);

        Json body;
        std::string perr;
        if (!Json::parse(req.body, body, &perr) || !body.is_obj()) {
            send_error(fd, 400, "Bad Request", "Invalid JSON body: " + perr);
            return;
        }

        GenerationRequest greq;
        greq.use_mtp = cfg_.default_use_mtp;
        parse_common_sampling(body, greq, cfg_.default_max_tokens);
        bool stream = body.get("stream").as_bool(false);
        std::string req_model = body.get("model").as_str(cfg_.model_alias);
        if (req_model.empty()) req_model = cfg_.model_alias;

        ReasoningEffort effort = cfg_.default_reasoning_effort;
        ToolSchemaMap tool_schemas;
        bool has_tools = false;
        if (is_chat) {
            if (!body.has("messages") || !body.get("messages").is_arr()) {
                send_error(fd, 400, "Bad Request", "Missing 'messages' array");
                return;
            }
            std::vector<ChatMessage> msgs;
            for (const auto& m : body.get("messages").aval) {
                if (!m.is_obj()) continue;
                ChatMessage cm;
                cm.role = m.get("role").as_str("user");
                const auto& c = m.get("content");
                if (c.is_str()) {
                    cm.content = c.as_str();
                } else if (c.is_arr()) {
                    for (const auto& part : c.aval) {
                        if (part.is_str()) {
                            cm.content += part.as_str();
                        } else if (part.is_obj() && part.get("type").as_str() == "text") {
                            cm.content += part.get("text").as_str();
                        }
                    }
                }
                if (m.has("reasoning_content") && m.get("reasoning_content").is_str()) {
                    cm.reasoning_content = m.get("reasoning_content").as_str();
                } else if (m.has("reasoning") && m.get("reasoning").is_str()) {
                    cm.reasoning_content = m.get("reasoning").as_str();
                }
                if (m.has("tool_call_id") && m.get("tool_call_id").is_str()) {
                    cm.tool_call_id = m.get("tool_call_id").as_str();
                }
                std::vector<std::string> incoming_args_canonical;
                if (m.has("tool_calls") && m.get("tool_calls").is_arr()) {
                    for (const auto& tcj : m.get("tool_calls").aval) {
                        if (!tcj.is_obj()) continue;
                        ToolCall tc;
                        tc.id = tcj.get("id").as_str();
                        const Json& fn = (tcj.has("function") && tcj.get("function").is_obj())
                                         ? tcj.get("function") : tcj;
                        tc.name = fn.get("name").as_str();
                        Json args_obj;
                        std::string raw_args_str;
                        if (fn.has("arguments")) {
                            const auto& a = fn.get("arguments");
                            if (a.is_obj()) {
                                args_obj = a;
                            } else if (a.is_str()) {
                                raw_args_str = a.as_str();
                                if (!trim_ascii(raw_args_str).empty()) {
                                    Json::parse(raw_args_str, args_obj);
                                }
                            }
                        }
                        if (args_obj.is_obj()) {
                            for (const auto& kv : args_obj.oval) {
                                std::string val_str = kv.second.is_str() ? kv.second.sval : kv.second.dump();
                                tc.params.push_back({kv.first, std::move(val_str)});
                            }
                        }
                        if (!tc.name.empty()) {
                            incoming_args_canonical.push_back(
                                args_obj.is_obj() ? args_obj.dump() : canonicalize_json_str(raw_args_str));
                            cm.tool_calls.push_back(std::move(tc));
                        }
                    }
                }
                resolve_cached_assistant_turn(cm, incoming_args_canonical);
                msgs.push_back(std::move(cm));
            }
            if (msgs.empty()) {
                send_error(fd, 400, "Bad Request", "'messages' must not be empty");
                return;
            }

            // Parse OpenAI `tools` definitions (unless tool_choice == "none")
            bool tool_choice_none = (body.has("tool_choice") && body.get("tool_choice").is_str() &&
                                     to_lower_ascii(body.get("tool_choice").as_str()) == "none");
            std::vector<std::string> tools_json;
            if (!tool_choice_none && body.has("tools") && body.get("tools").is_arr()) {
                for (const auto& t : body.get("tools").aval) {
                    if (!t.is_obj()) continue;
                    Json norm = Json::object();
                    const Json* fn_ptr = nullptr;
                    if (t.get("type").as_str() == "function" && t.has("function") && t.get("function").is_obj()) {
                        norm = t;
                        fn_ptr = &t.get("function");
                    } else if (t.has("function") && t.get("function").is_obj()) {
                        norm["type"] = "function";
                        norm["function"] = t.get("function");
                        fn_ptr = &t.get("function");
                    } else {
                        norm["type"] = "function";
                        norm["function"] = t;
                        fn_ptr = &t;
                    }
                    tools_json.push_back(norm.dump());
                    if (fn_ptr && fn_ptr->has("name") && fn_ptr->get("name").is_str()) {
                        std::string fname = fn_ptr->get("name").as_str();
                        auto& pmap = tool_schemas[fname];
                        if (fn_ptr->has("parameters") && fn_ptr->get("parameters").is_obj()) {
                            const auto& params = fn_ptr->get("parameters");
                            if (params.has("properties") && params.get("properties").is_obj()) {
                                for (const auto& kv : params.get("properties").oval) {
                                    if (kv.second.is_obj() && kv.second.has("type") && kv.second.get("type").is_str()) {
                                        pmap[kv.first] = kv.second.get("type").as_str();
                                    }
                                }
                            }
                        }
                    }
                }
            }
            has_tools = !tools_json.empty();

            bool has_enable_thinking = false;
            bool enable_thinking = (effort != ReasoningEffort::Off);
            if (body.has("enable_thinking") && body.get("enable_thinking").is_bool()) {
                has_enable_thinking = true;
                enable_thinking = body.get("enable_thinking").as_bool();
            }
            if (body.has("chat_template_kwargs") && body.get("chat_template_kwargs").is_obj()) {
                const auto& ctk = body.get("chat_template_kwargs");
                if (ctk.has("enable_thinking") && ctk.get("enable_thinking").is_bool()) {
                    has_enable_thinking = true;
                    enable_thinking = ctk.get("enable_thinking").as_bool();
                }
            }
            if (has_enable_thinking) {
                if (!enable_thinking) {
                    effort = ReasoningEffort::Off;
                } else if (effort == ReasoningEffort::Off) {
                    effort = ReasoningEffort::Low;
                }
            }

            std::string re_str;
            bool has_re = false;
            if (body.has("chat_template_kwargs") && body.get("chat_template_kwargs").is_obj()) {
                const auto& ctk = body.get("chat_template_kwargs");
                if (ctk.has("reasoning_effort") && ctk.get("reasoning_effort").is_str()) {
                    re_str = ctk.get("reasoning_effort").as_str();
                    has_re = true;
                }
            }
            if (body.has("reasoning_effort") && body.get("reasoning_effort").is_str()) {
                re_str = body.get("reasoning_effort").as_str();
                has_re = true;
            }
            if (has_re) {
                if (!parse_reasoning_effort(re_str, effort)) {
                    send_error(fd, 400, "Bad Request",
                               "Invalid 'reasoning_effort': '" + re_str +
                               "'. Supported values are off, low, high, xhigh.");
                    return;
                }
            }

            int rbudget = cfg_.default_reasoning_budget;
            auto read_budget = [&](const Json& obj) {
                if (obj.has("thinking_budget") && obj.get("thinking_budget").is_num())
                    rbudget = obj.get("thinking_budget").as_int(rbudget);
                if (obj.has("thinking_token_budget") && obj.get("thinking_token_budget").is_num())
                    rbudget = obj.get("thinking_token_budget").as_int(rbudget);
                if (obj.has("reasoning_budget") && obj.get("reasoning_budget").is_num())
                    rbudget = obj.get("reasoning_budget").as_int(rbudget);
            };
            if (body.has("chat_template_kwargs") && body.get("chat_template_kwargs").is_obj()) {
                read_budget(body.get("chat_template_kwargs"));
            }
            read_budget(body);
            if (rbudget == 0) {
                effort = ReasoningEffort::Off;
            }

            std::string rbudget_msg = cfg_.default_reasoning_budget_message;
            if (body.has("reasoning_budget_message") && body.get("reasoning_budget_message").is_str()) {
                rbudget_msg = body.get("reasoning_budget_message").as_str();
            }

            greq.prompt_tokens = tokenizer_.format_chat(msgs, effort, tools_json);
            greq.parse_thinking = true;
            greq.start_in_thinking = (effort != ReasoningEffort::Off);
            greq.reasoning_budget = rbudget;
            greq.reasoning_budget_message = std::move(rbudget_msg);
        } else {
            if (!body.has("prompt") || !body.get("prompt").is_str()) {
                send_error(fd, 400, "Bad Request", "Missing string 'prompt'");
                return;
            }
            greq.prompt_tokens = tokenizer_.encode(body.get("prompt").as_str(), true);
            greq.parse_thinking = false;
            greq.start_in_thinking = false;
        }

        if ((int)greq.prompt_tokens.size() >= engine_.max_ctx()) {
            send_error(fd, 400, "Bad Request", "Prompt exceeds max context length");
            return;
        }

        uint64_t rid = ++req_counter_;
        int64_t created = (int64_t)std::time(nullptr);
        std::string req_id = (is_chat ? "chatcmpl-rq-" : "cmpl-rq-") + std::to_string(rid);

        std::lock_guard<std::mutex> lk(gen_mu_);

        if (stream) {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(fd, sse_hdr)) return;

            if (is_chat) {
                Json c0 = Json::object();
                c0["id"] = req_id;
                c0["object"] = "chat.completion.chunk";
                c0["created"] = created;
                c0["model"] = req_model;
                Json ch = Json::object();
                ch["index"] = 0;
                Json delta = Json::object();
                delta["role"] = "assistant";
                ch["delta"] = delta;
                ch["finish_reason"] = nullptr;
                Json choices = Json::array();
                choices.push(ch);
                c0["choices"] = choices;
                if (!send_str(fd, "data: " + c0.dump() + "\n\n")) return;
            }

            auto send_sse_delta = [&](const Json& delta_obj) -> bool {
                Json chunk = Json::object();
                chunk["id"] = req_id;
                chunk["object"] = "chat.completion.chunk";
                chunk["created"] = created;
                chunk["model"] = req_model;
                Json ch = Json::object();
                ch["index"] = 0;
                ch["delta"] = delta_obj;
                ch["finish_reason"] = nullptr;
                Json choices = Json::array();
                choices.push(ch);
                chunk["choices"] = choices;
                return send_str(fd, "data: " + chunk.dump() + "\n\n");
            };

            auto send_sse_tool_call = [&](int idx, const ParsedToolCall& tc) -> bool {
                // Chunk 1: OpenAI standard header (index, id, type, function.name, empty arguments)
                Json fn1 = Json::object();
                fn1["name"] = tc.name;
                fn1["arguments"] = "";
                Json tc1 = Json::object();
                tc1["index"] = idx;
                tc1["id"] = tc.id;
                tc1["type"] = "function";
                tc1["function"] = fn1;
                Json tcs1 = Json::array();
                tcs1.push(tc1);
                Json d1 = Json::object();
                d1["tool_calls"] = tcs1;
                if (!send_sse_delta(d1)) return false;

                // Chunk 2: arguments payload
                Json fn2 = Json::object();
                fn2["arguments"] = tc.arguments_json;
                Json tc2 = Json::object();
                tc2["index"] = idx;
                tc2["function"] = fn2;
                Json tcs2 = Json::array();
                tcs2.push(tc2);
                Json d2 = Json::object();
                d2["tool_calls"] = tcs2;
                return send_sse_delta(d2);
            };

            StreamToolParser tool_parser{tool_schemas, rid, "", false, {}};
            std::string streamed_clean_text;

            greq.on_delta = [&](const std::string& content_d, const std::string& reasoning_d) -> bool {
                if (!is_chat) {
                    Json chunk = Json::object();
                    chunk["id"] = req_id;
                    chunk["object"] = "text_completion";
                    chunk["created"] = created;
                    chunk["model"] = req_model;
                    Json ch = Json::object();
                    ch["index"] = 0;
                    ch["text"] = content_d;
                    ch["finish_reason"] = nullptr;
                    Json choices = Json::array();
                    choices.push(ch);
                    chunk["choices"] = choices;
                    return send_str(fd, "data: " + chunk.dump() + "\n\n");
                }
                if (!reasoning_d.empty()) {
                    Json delta = Json::object();
                    delta["reasoning_content"] = reasoning_d;
                    if (!send_sse_delta(delta)) return false;
                }
                if (!content_d.empty()) {
                    if (has_tools) {
                        return tool_parser.feed(
                            content_d,
                            [&](const std::string& txt) -> bool {
                                streamed_clean_text += txt;
                                Json delta = Json::object();
                                delta["content"] = txt;
                                return send_sse_delta(delta);
                            },
                            send_sse_tool_call);
                    } else {
                        streamed_clean_text += content_d;
                        Json delta = Json::object();
                        delta["content"] = content_d;
                        return send_sse_delta(delta);
                    }
                }
                return true;
            };

            GenerationResult res = generator_.generate(greq);
            if (is_chat && has_tools && res.finish_reason != "abort") {
                tool_parser.finish(
                    [&](const std::string& txt) -> bool {
                        streamed_clean_text += txt;
                        Json delta = Json::object();
                        delta["content"] = txt;
                        return send_sse_delta(delta);
                    },
                    send_sse_tool_call);
            }
            if (is_chat && !tool_parser.calls.empty() && res.finish_reason == "stop") {
                res.finish_reason = "tool_calls";
            }
            if (is_chat && res.finish_reason != "abort") {
                std::vector<std::string> tc_ids, tc_names, tc_args;
                tc_ids.reserve(tool_parser.calls.size());
                tc_names.reserve(tool_parser.calls.size());
                tc_args.reserve(tool_parser.calls.size());
                for (const auto& tc : tool_parser.calls) {
                    tc_ids.push_back(tc.id);
                    tc_names.push_back(tc.name);
                    tc_args.push_back(tc.arguments_json);
                }
                record_cached_assistant_turn(effort, res, streamed_clean_text, tc_ids, tc_names, tc_args);
            }

            // Final chunk with finish_reason + usage + timings
            Json fin = Json::object();
            fin["id"] = req_id;
            fin["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
            fin["created"] = created;
            fin["model"] = req_model;
            Json ch = Json::object();
            ch["index"] = 0;
            if (is_chat) ch["delta"] = Json::object();
            else         ch["text"] = "";
            ch["finish_reason"] = res.finish_reason;
            Json choices = Json::array();
            choices.push(ch);
            fin["choices"] = choices;
            fin["usage"] = build_usage_json(res);
            fin["timings"] = build_timings_json(res);
            send_str(fd, "data: " + fin.dump() + "\n\n");
            send_str(fd, "data: [DONE]\n\n");

            fprintf(stderr, "[server] #%llu %s stream | effort=%s | prompt=%d (cached=%d, %.1f t/s) | gen=%d (think=%d%s, tools=%zu, max=%d, finish=%s, %.1f t/s)%s\n",
                    (unsigned long long)rid, is_chat ? "chat" : "cmpl",
                    is_chat ? reasoning_effort_to_string(effort) : "-",
                    res.prompt_tokens, res.cached_prompt_tokens,
                    res.prefill_ms > 0 ? (res.prompt_tokens - res.cached_prompt_tokens) * 1000.0 / res.prefill_ms : 0.0,
                    res.completion_tokens, res.thinking_tokens,
                    res.thinking_budget_hit ? "[budget]" : "",
                    tool_parser.calls.size(),
                    greq.max_tokens, res.finish_reason.c_str(),
                    res.decode_ms > 0 ? res.completion_tokens * 1000.0 / res.decode_ms : 0.0,
                    res.mtp_drafted > 0 ? " [MTP]" : "");

            generator_.maybe_promote_hot_experts();
            return;
        }

        // Non-streaming response
        GenerationResult res = generator_.generate(greq);

        std::string final_content = res.content;
        std::vector<ParsedToolCall> parsed_calls;
        if (is_chat && has_tools) {
            StreamToolParser tool_parser{tool_schemas, rid, "", false, {}};
            std::string clean_text;
            auto collect_text = [&](const std::string& txt) -> bool { clean_text += txt; return true; };
            auto collect_call = [&](int, const ParsedToolCall&) -> bool { return true; };
            tool_parser.feed(res.content, collect_text, collect_call);
            tool_parser.finish(collect_text, collect_call);
            if (!tool_parser.calls.empty()) {
                final_content = trim_ascii(clean_text);
                parsed_calls = std::move(tool_parser.calls);
                if (res.finish_reason == "stop") res.finish_reason = "tool_calls";
            }
        }
        if (is_chat && res.finish_reason != "abort") {
            std::vector<std::string> tc_ids, tc_names, tc_args;
            tc_ids.reserve(parsed_calls.size());
            tc_names.reserve(parsed_calls.size());
            tc_args.reserve(parsed_calls.size());
            for (const auto& tc : parsed_calls) {
                tc_ids.push_back(tc.id);
                tc_names.push_back(tc.name);
                tc_args.push_back(tc.arguments_json);
            }
            record_cached_assistant_turn(effort, res, final_content, tc_ids, tc_names, tc_args);
        }

        Json out = Json::object();
        out["id"] = req_id;
        out["object"] = is_chat ? "chat.completion" : "text_completion";
        out["created"] = created;
        out["model"] = req_model;

        Json ch = Json::object();
        ch["index"] = 0;
        if (is_chat) {
            Json msg = Json::object();
            msg["role"] = "assistant";
            if (final_content.empty() && !parsed_calls.empty()) {
                msg["content"] = nullptr;
            } else {
                msg["content"] = final_content;
            }
            if (!res.reasoning_content.empty()) {
                msg["reasoning_content"] = res.reasoning_content;
            }
            if (!parsed_calls.empty()) {
                Json tcs = Json::array();
                for (const auto& tc : parsed_calls) {
                    Json fn = Json::object();
                    fn["name"] = tc.name;
                    fn["arguments"] = tc.arguments_json;
                    Json item = Json::object();
                    item["id"] = tc.id;
                    item["type"] = "function";
                    item["function"] = fn;
                    tcs.push(item);
                }
                msg["tool_calls"] = tcs;
            }
            ch["message"] = msg;
        } else {
            ch["text"] = res.content;
        }
        ch["finish_reason"] = res.finish_reason;
        Json choices = Json::array();
        choices.push(ch);
        out["choices"] = choices;
        out["usage"] = build_usage_json(res);
        out["timings"] = build_timings_json(res);

        send_json_response(fd, 200, "OK", out.dump());

        fprintf(stderr, "[server] #%llu %s | effort=%s | prompt=%d (cached=%d, %.1f t/s) | gen=%d (think=%d%s, tools=%zu, max=%d, finish=%s, %.1f t/s)%s\n",
                (unsigned long long)rid, is_chat ? "chat" : "cmpl",
                is_chat ? reasoning_effort_to_string(effort) : "-",
                res.prompt_tokens, res.cached_prompt_tokens,
                res.prefill_ms > 0 ? (res.prompt_tokens - res.cached_prompt_tokens) * 1000.0 / res.prefill_ms : 0.0,
                res.completion_tokens, res.thinking_tokens,
                res.thinking_budget_hit ? "[budget]" : "",
                parsed_calls.size(),
                greq.max_tokens, res.finish_reason.c_str(),
                res.decode_ms > 0 ? res.completion_tokens * 1000.0 / res.decode_ms : 0.0,
                res.mtp_drafted > 0 ? " [MTP]" : "");

        generator_.maybe_promote_hot_experts();
        return;
    }

    send_error(fd, 404, "Not Found", "Unknown endpoint: " + req.path);
}

} // namespace rq
