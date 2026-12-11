#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace rq {

struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ };
    Type type = NUL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<Json> aval;
    std::map<std::string, Json> oval;

    Json() = default;
    Json(std::nullptr_t) : type(NUL) {}
    Json(bool b) : type(BOOL), bval(b) {}
    Json(int v) : type(NUM), nval((double)v) {}
    Json(int64_t v) : type(NUM), nval((double)v) {}
    Json(size_t v) : type(NUM), nval((double)v) {}
    Json(double v) : type(NUM), nval(v) {}
    Json(const char* s) : type(STR), sval(s ? s : "") {}
    Json(std::string s) : type(STR), sval(std::move(s)) {}

    static Json array() { Json j; j.type = ARR; return j; }
    static Json object() { Json j; j.type = OBJ; return j; }

    bool is_null() const { return type == NUL; }
    bool is_bool() const { return type == BOOL; }
    bool is_num()  const { return type == NUM; }
    bool is_str()  const { return type == STR; }
    bool is_arr()  const { return type == ARR; }
    bool is_obj()  const { return type == OBJ; }

    bool has(const std::string& k) const { return type == OBJ && oval.find(k) != oval.end(); }
    const Json& get(const std::string& k) const {
        static const Json null_j;
        if (type != OBJ) return null_j;
        auto it = oval.find(k);
        return it != oval.end() ? it->second : null_j;
    }
    Json& operator[](const std::string& k) {
        if (type != OBJ) { type = OBJ; oval.clear(); }
        return oval[k];
    }
    void push(Json v) {
        if (type != ARR) { type = ARR; aval.clear(); }
        aval.push_back(std::move(v));
    }

    std::string as_str(const std::string& def = "") const { return type == STR ? sval : def; }
    double as_num(double def = 0.0) const { return type == NUM ? nval : def; }
    int as_int(int def = 0) const { return type == NUM ? (int)std::llround(nval) : def; }
    bool as_bool(bool def = false) const { return type == BOOL ? bval : def; }

    static std::string escape_str(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        out += buf;
                    } else {
                        out.push_back((char)c);
                    }
                    break;
            }
        }
        out.push_back('"');
        return out;
    }

    std::string dump() const {
        switch (type) {
            case NUL: return "null";
            case BOOL: return bval ? "true" : "false";
            case NUM: {
                if (!std::isfinite(nval)) return "null";
                double iv;
                if (std::modf(nval, &iv) == 0.0 && std::fabs(nval) < 9e15) {
                    return std::to_string((long long)iv);
                }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.6g", nval);
                return buf;
            }
            case STR: return escape_str(sval);
            case ARR: {
                std::string out = "[";
                for (size_t i = 0; i < aval.size(); ++i) {
                    if (i) out.push_back(',');
                    out += aval[i].dump();
                }
                out.push_back(']');
                return out;
            }
            case OBJ: {
                std::string out = "{";
                bool first = true;
                for (const auto& kv : oval) {
                    if (!first) out.push_back(',');
                    first = false;
                    out += escape_str(kv.first);
                    out.push_back(':');
                    out += kv.second.dump();
                }
                out.push_back('}');
                return out;
            }
        }
        return "null";
    }

    static bool parse(const std::string& src, Json& out, std::string* err = nullptr) {
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) ++pos;
        };
        auto append_utf8 = [](std::string& dst, uint32_t cp) {
            if (cp < 0x80) dst.push_back((char)cp);
            else if (cp < 0x800) {
                dst.push_back((char)(0xC0 | (cp >> 6)));
                dst.push_back((char)(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                dst.push_back((char)(0xE0 | (cp >> 12)));
                dst.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                dst.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                dst.push_back((char)(0xF0 | (cp >> 18)));
                dst.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                dst.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                dst.push_back((char)(0x80 | (cp & 0x3F)));
            }
        };
        auto parse_hex4 = [&](uint32_t& val) -> bool {
            if (pos + 4 > src.size()) return false;
            val = 0;
            for (int i = 0; i < 4; ++i) {
                char c = src[pos++];
                val <<= 4;
                if (c >= '0' && c <= '9') val |= (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') val |= (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') val |= (uint32_t)(c - 'A' + 10);
                else return false;
            }
            return true;
        };
        auto parse_str = [&](std::string& s) -> bool {
            if (pos >= src.size() || src[pos] != '"') return false;
            ++pos;
            s.clear();
            while (pos < src.size()) {
                char c = src[pos++];
                if (c == '"') return true;
                if (c == '\\') {
                    if (pos >= src.size()) return false;
                    char e = src[pos++];
                    switch (e) {
                        case '"':  s.push_back('"');  break;
                        case '\\': s.push_back('\\'); break;
                        case '/':  s.push_back('/');  break;
                        case 'b':  s.push_back('\b'); break;
                        case 'f':  s.push_back('\f'); break;
                        case 'n':  s.push_back('\n'); break;
                        case 'r':  s.push_back('\r'); break;
                        case 't':  s.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = 0;
                            if (!parse_hex4(cp)) return false;
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= src.size() && src[pos] == '\\' && src[pos+1] == 'u') {
                                pos += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) return false;
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                }
                            }
                            append_utf8(s, cp);
                            break;
                        }
                        default: return false;
                    }
                } else {
                    s.push_back(c);
                }
            }
            return false;
        };

        auto parse_val = [&](auto& self, Json& v) -> bool {
            skip_ws();
            if (pos >= src.size()) return false;
            char c = src[pos];
            if (c == '"') {
                v.type = STR;
                return parse_str(v.sval);
            }
            if (c == '{') {
                v = Json::object();
                ++pos;
                skip_ws();
                if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
                while (pos < src.size()) {
                    skip_ws();
                    std::string k;
                    if (!parse_str(k)) return false;
                    skip_ws();
                    if (pos >= src.size() || src[pos] != ':') return false;
                    ++pos;
                    Json child;
                    if (!self(self, child)) return false;
                    v.oval[std::move(k)] = std::move(child);
                    skip_ws();
                    if (pos >= src.size()) return false;
                    if (src[pos] == '}') { ++pos; return true; }
                    if (src[pos] != ',') return false;
                    ++pos;
                }
                return false;
            }
            if (c == '[') {
                v = Json::array();
                ++pos;
                skip_ws();
                if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
                while (pos < src.size()) {
                    Json child;
                    if (!self(self, child)) return false;
                    v.aval.push_back(std::move(child));
                    skip_ws();
                    if (pos >= src.size()) return false;
                    if (src[pos] == ']') { ++pos; return true; }
                    if (src[pos] != ',') return false;
                    ++pos;
                }
                return false;
            }
            if (src.compare(pos, 4, "true") == 0)  { pos += 4; v = Json(true); return true; }
            if (src.compare(pos, 5, "false") == 0) { pos += 5; v = Json(false); return true; }
            if (src.compare(pos, 4, "null") == 0)  { pos += 4; v = Json(nullptr); return true; }
            if (c == '-' || (c >= '0' && c <= '9')) {
                const char* start = src.c_str() + pos;
                char* endp = nullptr;
                double d = std::strtod(start, &endp);
                if (endp == start) return false;
                pos = (size_t)(endp - src.c_str());
                v = Json(d);
                return true;
            }
            return false;
        };

        if (!parse_val(parse_val, out)) {
            if (err) *err = "JSON parse error at offset " + std::to_string(pos);
            return false;
        }
        return true;
    }

    static bool parse_strict(const std::string& src, Json& out) {
        if (!parse(src, out)) return false;
        // Re-check with trailing whitespace validation: quick check via parse + end check
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) ++pos;
        };
        // Find trimmed end: verify no non-ws trailing garbage by ensuring exact value consumption
        std::string trimmed = src;
        while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\t' || trimmed.back() == '\r' || trimmed.back() == '\n'))
            trimmed.pop_back();
        size_t start = 0;
        while (start < trimmed.size() && (trimmed[start] == ' ' || trimmed[start] == '\t' || trimmed[start] == '\r' || trimmed[start] == '\n'))
            ++start;
        trimmed = trimmed.substr(start);
        if (trimmed.empty()) return false;
        if (out.is_bool()) return trimmed == "true" || trimmed == "false";
        if (out.is_null()) return trimmed == "null";
        if (out.is_num()) {
            char* endp = nullptr;
            (void)std::strtod(trimmed.c_str(), &endp);
            return endp == trimmed.c_str() + trimmed.size();
        }
        if (out.is_str()) return trimmed.size() >= 2 && trimmed.front() == '"' && trimmed.back() == '"';
        if (out.is_arr()) return trimmed.size() >= 2 && trimmed.front() == '[' && trimmed.back() == ']';
        if (out.is_obj()) return trimmed.size() >= 2 && trimmed.front() == '{' && trimmed.back() == '}';
        (void)pos; (void)skip_ws;
        return false;
    }
};

} // namespace rq
