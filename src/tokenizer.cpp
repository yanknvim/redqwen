#include "tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <climits>

namespace rq {

static std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back((char)cp);
    } else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xF0 | (cp >> 18)));
        s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return s;
}

static uint32_t next_utf8_cp(const std::string& s, size_t& pos) {
    uint8_t c = (uint8_t)s[pos++];
    if (c < 0x80) return c;
    if ((c & 0xE0) == 0xC0 && pos < s.size()) {
        uint32_t cp = ((c & 0x1F) << 6) | ((uint8_t)s[pos++] & 0x3F);
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && pos + 1 < s.size()) {
        uint32_t cp = ((c & 0x0F) << 12) | (((uint8_t)s[pos] & 0x3F) << 6) | ((uint8_t)s[pos + 1] & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && pos + 2 < s.size()) {
        uint32_t cp = ((c & 0x07) << 18) | (((uint8_t)s[pos] & 0x3F) << 12) |
                      (((uint8_t)s[pos + 1] & 0x3F) << 6) | ((uint8_t)s[pos + 2] & 0x3F);
        pos += 3;
        return cp;
    }
    return c;
}

void Qwen4Tokenizer::init_byte_tables() {
    // Standard GPT-2 byte-to-unicode table
    bool in_bs[256] = {};
    for (int b = '!'; b <= '~'; ++b) in_bs[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) in_bs[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) in_bs[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = in_bs[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
        byte_to_utf8_[b] = cp_to_utf8(cp);
        cp_to_byte_[cp] = (uint8_t)b;
    }
}

bool Qwen4Tokenizer::load(const GGUFFile& gguf) {
    init_byte_tables();

    const auto* kv_toks   = gguf.get_kv("tokenizer.ggml.tokens");
    const auto* kv_merges = gguf.get_kv("tokenizer.ggml.merges");
    const auto* kv_types  = gguf.get_kv("tokenizer.ggml.token_type");
    if (!kv_toks || kv_toks->arr_str.empty()) {
        fprintf(stderr, "[tokenizer] Missing tokenizer.ggml.tokens in GGUF\n");
        return false;
    }

    eos_id_ = (int32_t)gguf.get_u64("tokenizer.ggml.eos_token_id", 248046);
    pad_id_ = (int32_t)gguf.get_u64("tokenizer.ggml.padding_token_id", 248044);

    const size_t V = kv_toks->arr_str.size();
    id_to_token_ = kv_toks->arr_str;
    id_to_bytes_.resize(V);
    token_to_id_.reserve(V * 2);
    special_tokens_.clear();

    for (size_t i = 0; i < V; ++i) {
        const std::string& tk = id_to_token_[i];
        token_to_id_[tk] = (int32_t)i;

        bool is_special = false;
        if (kv_types && i < kv_types->arr_i64.size() && kv_types->arr_i64[i] == 3) is_special = true;
        if (kv_types && i < kv_types->arr_u64.size() && kv_types->arr_u64[i] == 3) is_special = true;
        if ((tk.size() >= 4 && tk.front() == '<' && tk[1] == '|' && tk[tk.size()-2] == '|' && tk.back() == '>') ||
            tk == "<think>" || tk == "</think>") {
            is_special = true;
        }

        if (is_special) {
            id_to_bytes_[i] = tk;
            special_tokens_.push_back({tk, (int32_t)i});
        } else {
            // Decode GPT-2 byte-level unicode back to raw UTF-8 bytes
            std::string raw;
            size_t pos = 0;
            while (pos < tk.size()) {
                uint32_t cp = next_utf8_cp(tk, pos);
                auto it = cp_to_byte_.find(cp);
                if (it != cp_to_byte_.end()) raw.push_back((char)it->second);
                else raw += cp_to_utf8(cp);
            }
            id_to_bytes_[i] = std::move(raw);
        }
    }

    // Sort special tokens longest-first for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    auto find_sp = [&](const char* name, int32_t def) -> int32_t {
        auto it = token_to_id_.find(name);
        return it != token_to_id_.end() ? it->second : def;
    };
    im_start_id_        = find_sp("<|im_start|>", 248045);
    im_end_id_          = find_sp("<|im_end|>", 248046);
    think_start_id_     = find_sp("<think>", 248068);
    think_end_id_       = find_sp("</think>", 248069);
    tool_call_start_id_ = find_sp("<tool_call>", 248058);
    tool_call_end_id_   = find_sp("</tool_call>", 248059);

    if (kv_merges) {
        merge_ranks_.reserve(kv_merges->arr_str.size() * 2);
        for (size_t r = 0; r < kv_merges->arr_str.size(); ++r) {
            merge_ranks_[kv_merges->arr_str[r]] = (int32_t)r;
        }
    }
    fprintf(stderr, "[tokenizer] Loaded Qwen4 BPE: vocab=%zu, merges=%zu, special=%zu\n",
            V, merge_ranks_.size(), special_tokens_.size());
    return true;
}

static bool is_ascii_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}
static bool is_unicode_letter(uint32_t cp) {
    if (is_ascii_letter(cp)) return true;
    if (cp < 0x80) return false;
    // Broad UTF-8 letter/CJK check (excludes common CJK/ASCII punctuation & whitespace)
    if (cp == 0x3000 || cp == 0x00A0) return false;
    // U+3005 IDEOGRAPHIC ITERATION MARK (々) and U+3006 IDEOGRAPHIC CLOSING MARK (〆) are \p{L}
    if (cp == 0x3005 || cp == 0x3006) return true;
    // full-width digits (０..９) and the ideographic zero (〇) are \p{N}, never \p{L}
    if (cp >= 0xFF10 && cp <= 0xFF19) return false;
    if (cp == 0x3007) return false;
    if ((cp >= 0x3001 && cp <= 0x303F) || (cp >= 0xFF01 && cp <= 0xFF0F) ||
        (cp >= 0xFF1A && cp <= 0xFF20) || (cp >= 0x2000 && cp <= 0x206F)) return false;
    return true;
}
static bool is_digit_cp(uint32_t cp) {
    // Qwen4's pre-tokenizer matches \p{N}: ASCII digits, full-width digits, ideographic zero.
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19) || cp == 0x3007;
}
static bool is_ws_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f';
}

// Qwen2/Qwen3/Qwen4-style pre-tokenizer splitting UTF-8 string into BPE pieces
void Qwen4Tokenizer::encode_ordinary(const std::string& text, std::vector<int32_t>& out) const {
    const size_t n = text.size();
    size_t i = 0;

    auto peek_cp = [&](size_t p, size_t& next_p) -> uint32_t {
        next_p = p;
        return next_utf8_cp(text, next_p);
    };

    while (i < n) {
        size_t p1;
        uint32_t c0 = peek_cp(i, p1);

        // 1. Contractions: 's 't 're 've 'm 'll 'd (case-insensitive)
        if (c0 == '\'' && p1 < n) {
            char a = text[p1] | 32;
            char b = (p1 + 1 < n) ? (text[p1 + 1] | 32) : 0;
            if ((a == 's' || a == 't' || a == 'm' || a == 'd') &&
                (p1 + 1 >= n || !is_ascii_letter((uint8_t)text[p1 + 1]))) {
                bpe_piece(text.substr(i, p1 + 1 - i), out);
                i = p1 + 1;
                continue;
            }
            if (((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) &&
                (p1 + 2 >= n || !is_ascii_letter((uint8_t)text[p1 + 2]))) {
                bpe_piece(text.substr(i, p1 + 2 - i), out);
                i = p1 + 2;
                continue;
            }
        }

        // 2. Single digit (Qwen tokenizes digits individually!)
        if (is_digit_cp(c0)) {
            bpe_piece(text.substr(i, p1 - i), out);
            i = p1;
            continue;
        }

        // 3. Optional non-letter/non-digit/non-newline prefix + 1+ letters (e.g. " word")
        if (is_unicode_letter(c0)) {
            size_t j = p1;
            while (j < n) {
                size_t np;
                uint32_t cj = peek_cp(j, np);
                if (!is_unicode_letter(cj)) break;
                j = np;
            }
            bpe_piece(text.substr(i, j - i), out);
            i = j;
            continue;
        }
        if (c0 != '\r' && c0 != '\n' && p1 < n) {
            size_t p2;
            uint32_t c1 = peek_cp(p1, p2);
            if (is_unicode_letter(c1)) {
                size_t j = p2;
                while (j < n) {
                    size_t np;
                    uint32_t cj = peek_cp(j, np);
                    if (!is_unicode_letter(cj)) break;
                    j = np;
                }
                bpe_piece(text.substr(i, j - i), out);
                i = j;
                continue;
            }
        }

        // 4. Optional single space + 1+ punctuation/symbols + optional trailing newlines: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        {
            auto is_punct = [&](uint32_t cp) {
                return !is_ws_cp(cp) && !is_unicode_letter(cp) && !is_digit_cp(cp);
            };
            size_t ps = i;
            bool match_punct = false;
            if (is_punct(c0)) {
                ps = p1;
                match_punct = true;
            } else if (c0 == ' ' && p1 < n) {
                size_t p2;
                uint32_t c1 = peek_cp(p1, p2);
                if (is_punct(c1)) {
                    ps = p2;
                    match_punct = true;
                }
            }
            if (match_punct) {
                size_t j = ps;
                while (j < n) {
                    size_t np;
                    uint32_t cj = peek_cp(j, np);
                    if (!is_punct(cj)) break;
                    j = np;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                bpe_piece(text.substr(i, j - i), out);
                i = j;
                continue;
            }
        }

        // 5. Newlines: `[\r\n]+`
        if (c0 == '\r' || c0 == '\n') {
            size_t j = p1;
            while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
            bpe_piece(text.substr(i, j - i), out);
            i = j;
            continue;
        }

        // 6. Whitespace runs: `\s*[\r\n]+|\s+(?!\S)|\s+`
        if (is_ws_cp(c0)) {
            size_t j = p1;
            while (j < n) {
                size_t np;
                uint32_t cj = peek_cp(j, np);
                if (!is_ws_cp(cj) || cj == '\r' || cj == '\n') break;
                j = np;
            }
            if (j < n && (text[j] == '\r' || text[j] == '\n')) {
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                bpe_piece(text.substr(i, j - i), out);
                i = j;
            } else if (j < n && j - i > 1) {
                // `\s+(?!\S)` leaves 1 trailing space for the following word/punct
                bpe_piece(text.substr(i, j - 1 - i), out);
                i = j - 1;
            } else {
                bpe_piece(text.substr(i, j - i), out);
                i = j;
            }
            continue;
        }

        // Fallback (should not reach)
        bpe_piece(text.substr(i, p1 - i), out);
        i = p1;
    }
}

void Qwen4Tokenizer::bpe_piece(const std::string& raw_bytes, std::vector<int32_t>& out) const {
    if (raw_bytes.empty()) return;

    // Fast path: check if entire byte-mapped piece is directly in vocab!
    std::string mapped;
    mapped.reserve(raw_bytes.size() * 2);
    for (unsigned char b : raw_bytes) mapped += byte_to_utf8_[b];
    auto direct = token_to_id_.find(mapped);
    if (direct != token_to_id_.end()) {
        out.push_back(direct->second);
        return;
    }

    std::vector<std::string> syms;
    syms.reserve(raw_bytes.size());
    for (unsigned char b : raw_bytes) syms.push_back(byte_to_utf8_[b]);

    while (syms.size() > 1) {
        int best_rank = INT_MAX;
        size_t best_idx = 0;
        std::string key;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            key.clear();
            key.append(syms[i]);
            key.push_back(' ');
            key.append(syms[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == INT_MAX) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + best_idx + 1);
    }

    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) out.push_back(it->second);
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!allow_special) {
        encode_ordinary(text, out);
        return out;
    }

    size_t pos = 0;
    while (pos < text.size()) {
        // Find earliest special token occurrence
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& sp : special_tokens_) {
            size_t f = text.find(sp.first, pos);
            if (f != std::string::npos) {
                if (best_pos == std::string::npos || f < best_pos ||
                    (f == best_pos && sp.first.size() > best_len)) {
                    best_pos = f;
                    best_len = sp.first.size();
                    best_id  = sp.second;
                }
            }
        }
        if (best_pos == std::string::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || (size_t)id >= id_to_bytes_.size()) return "";
    return id_to_bytes_[id];
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

const char* reasoning_effort_to_string(ReasoningEffort effort) {
    switch (effort) {
        case ReasoningEffort::Off:   return "off";
        case ReasoningEffort::Low:   return "low";
        case ReasoningEffort::High:  return "high";
        case ReasoningEffort::XHigh: return "xhigh";
    }
    return "low";
}

bool parse_reasoning_effort(const std::string& s, ReasoningEffort& out) {
    std::string lower;
    lower.reserve(s.size());
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') lower.push_back((char)(c - 'A' + 'a'));
        else lower.push_back(c);
    }
    if (lower == "off" || lower == "none" || lower == "disabled") {
        out = ReasoningEffort::Off;
        return true;
    }
    if (lower == "low" || lower == "minimal" || lower == "medium") {
        out = ReasoningEffort::Low;
        return true;
    }
    if (lower == "high") {
        out = ReasoningEffort::High;
        return true;
    }
    if (lower == "xhigh" || lower == "max" || lower == "extra_high" || lower == "extra-high") {
        out = ReasoningEffort::XHigh;
        return true;
    }
    return false;
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::vector<int32_t> Qwen4Tokenizer::format_chat(const std::vector<ChatMessage>& msgs, bool enable_thinking) const {
    return format_chat(msgs, enable_thinking ? ReasoningEffort::Low : ReasoningEffort::Off, {});
}

std::vector<int32_t> Qwen4Tokenizer::format_chat(const std::vector<ChatMessage>& msgs,
                                                 ReasoningEffort effort,
                                                 const std::vector<std::string>& tools_json) const {
    std::vector<int32_t> ids;
    auto push_ord = [&](const std::string& s) {
        encode_ordinary(s, ids);
    };

    // Reorder consecutive tool-result runs to match the preceding assistant tool_calls order
    // when every tool_call_id resolves (matches the official Qwen4 Jinja chat_template).
    std::vector<const ChatMessage*> ordered;
    ordered.reserve(msgs.size());
    std::vector<std::string> call_ids;
    std::vector<std::pair<int, const ChatMessage*>> pending_tools;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending_tools.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending_tools.begin(), pending_tools.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (const auto& kv : pending_tools) ordered.push_back(kv.second);
        pending_tools.clear();
        unresolved = false;
    };

    for (const auto& m : msgs) {
        if (m.role != "tool") {
            flush_pending();
            if (m.role == "assistant") {
                call_ids.clear();
                for (const auto& tc : m.tool_calls) {
                    if (!tc.id.empty()) call_ids.push_back(tc.id);
                }
            }
            ordered.push_back(&m);
        } else {
            int pos = -1;
            if (!m.tool_call_id.empty()) {
                for (int ci = 0; ci < (int)call_ids.size(); ++ci) {
                    if (call_ids[ci] == m.tool_call_id) { pos = ci; break; }
                }
            }
            if (pos < 0) unresolved = true;
            pending_tools.push_back({pos, &m});
        }
    }
    flush_pending();

    int last_user = -1;
    for (int i = 0; i < (int)ordered.size(); ++i) {
        if (ordered[i]->role == "user") last_user = i;
    }

    // The Qwen4 chat template always opens with the reasoning-effort system turn
    // (and optional # Tools block):
    //   <|im_start|>system\nReasoning effort is set to off|low|high|xhigh.[\n\n# Tools ...]<|im_end|>\n
    ids.push_back(im_start_id_);
    push_ord(std::string("system\nReasoning effort is set to ") + reasoning_effort_to_string(effort) + ".");
    if (!tools_json.empty()) {
        push_ord("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (const auto& tj : tools_json) {
            push_ord(tj);
            push_ord("\n");
        }
        push_ord("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        ids.push_back(tool_call_start_id_);
        push_ord("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        ids.push_back(tool_call_end_id_);
    }
    ids.push_back(im_end_id_);
    push_ord("\n");

    for (int i = 0; i < (int)ordered.size(); ++i) {
        const auto& m = *ordered[i];
        std::string role = (m.role == "developer") ? "system" : m.role;
        ids.push_back(im_start_id_);
        push_ord(role + "\n");
        if (role == "assistant") {
            const auto& raw = (i >= last_user)
                ? m.raw_assistant_tokens
                : m.raw_assistant_tokens_no_reasoning;
            if (!raw.empty()) {
                ids.insert(ids.end(), raw.begin(), raw.end());
            } else {
                std::string reasoning = (i >= last_user) ? trim_ws(m.reasoning_content) : "";
                std::string content   = trim_ws(m.content);
                ids.push_back(think_start_id_);
                if (!reasoning.empty()) {
                    push_ord(reasoning);
                }
                ids.push_back(think_end_id_);
                if (!content.empty()) {
                    push_ord(content);
                }
                for (const auto& tc : m.tool_calls) {
                    ids.push_back(tool_call_start_id_);
                    push_ord("\n<function=" + tc.name + ">\n");
                    for (const auto& kv : tc.params) {
                        push_ord("<parameter=" + kv.first + ">\n" + kv.second + "\n</parameter>\n");
                    }
                    push_ord("</function>\n");
                    ids.push_back(tool_call_end_id_);
                }
            }
        } else if (role == "tool") {
            push_ord(m.content);
            push_ord("\n");
        } else {
            push_ord(m.content);
        }
        ids.push_back(im_end_id_);
        push_ord("\n");
    }

    // Generation prompt: <|im_start|>assistant\n<think> (or <think></think> if reasoning effort is off)
    ids.push_back(im_start_id_);
    push_ord("assistant\n");
    ids.push_back(think_start_id_);
    if (effort == ReasoningEffort::Off) {
        ids.push_back(think_end_id_);
    }
    return ids;
}

} // namespace rq
