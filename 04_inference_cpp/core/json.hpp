#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace sdif {

class Json {
public:
    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json>;
    using Value = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

    Json() : value_(nullptr) {}
    Json(std::nullptr_t) : value_(nullptr) {}
    Json(bool b) : value_(b) {}
    Json(int v) : value_(static_cast<double>(v)) {}
    Json(std::int64_t v) : value_(static_cast<double>(v)) {}
    Json(std::size_t v) : value_(static_cast<double>(v)) {}
    Json(float v) : value_(static_cast<double>(v)) {}
    Json(double v) : value_(v) {}
    Json(const char* s) : value_(std::string(s)) {}
    Json(std::string s) : value_(std::move(s)) {}
    Json(Array a) : value_(std::move(a)) {}
    Json(Object o) : value_(std::move(o)) {}

    bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(value_); }
    bool is_bool() const noexcept { return std::holds_alternative<bool>(value_); }
    bool is_number() const noexcept { return std::holds_alternative<double>(value_); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(value_); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(value_); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(value_); }

    bool as_bool() const {
        if (!is_bool()) throw std::runtime_error("JSON value is not a boolean.");
        return std::get<bool>(value_);
    }

    double as_double() const {
        if (!is_number()) throw std::runtime_error("JSON value is not a number.");
        return std::get<double>(value_);
    }

    int as_int() const {
        return static_cast<int>(std::llround(as_double()));
    }

    std::int64_t as_int64() const {
        return static_cast<std::int64_t>(std::llround(as_double()));
    }

    const std::string& as_string() const {
        if (!is_string()) throw std::runtime_error("JSON value is not a string.");
        return std::get<std::string>(value_);
    }

    const Array& as_array() const {
        if (!is_array()) throw std::runtime_error("JSON value is not an array.");
        return std::get<Array>(value_);
    }

    Array& as_array() {
        if (!is_array()) throw std::runtime_error("JSON value is not an array.");
        return std::get<Array>(value_);
    }

    const Object& as_object() const {
        if (!is_object()) throw std::runtime_error("JSON value is not an object.");
        return std::get<Object>(value_);
    }

    Object& as_object() {
        if (!is_object()) throw std::runtime_error("JSON value is not an object.");
        return std::get<Object>(value_);
    }

    bool contains(const std::string& key) const {
        if (!is_object()) return false;
        const auto& obj = std::get<Object>(value_);
        return obj.find(key) != obj.end();
    }

    const Json& at(const std::string& key) const {
        const auto& obj = as_object();
        auto it = obj.find(key);
        if (it == obj.end()) {
            throw std::runtime_error("Missing JSON key: " + key);
        }
        return it->second;
    }

    Json& operator[](const std::string& key) {
        if (is_null()) {
            value_ = Object{};
        }
        return as_object()[key];
    }

    static Json parse(std::string_view input) {
        Parser p(input);
        Json result = p.parse_value(0);
        p.skip_ws();
        if (!p.eof()) {
            throw std::runtime_error("Unexpected trailing characters in JSON.");
        }
        return result;
    }

    std::string dump() const {
        std::string out;
        out.reserve(128);
        dump_into(out);
        return out;
    }

private:
    static void escape_string(std::string_view s, std::string& out) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        out.push_back('"');
    }

    void dump_into(std::string& out) const {
        if (is_null()) {
            out += "null";
        } else if (is_bool()) {
            out += std::get<bool>(value_) ? "true" : "false";
        } else if (is_number()) {
            const double v = std::get<double>(value_);
            if (!std::isfinite(v)) {
                out += "null";
            } else {
                const double rounded = std::trunc(v);
                if (v == rounded && std::fabs(v) < 9007199254740992.0) {
                    out += std::to_string(static_cast<std::int64_t>(rounded));
                } else {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%.7g", v);
                    out += buf;
                }
            }
        } else if (is_string()) {
            escape_string(std::get<std::string>(value_), out);
        } else if (is_array()) {
            out.push_back('[');
            const auto& arr = std::get<Array>(value_);
            for (std::size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                arr[i].dump_into(out);
            }
            out.push_back(']');
        } else {
            out.push_back('{');
            const auto& obj = std::get<Object>(value_);
            bool first = true;
            for (const auto& [k, v] : obj) {
                if (!first) out.push_back(',');
                first = false;
                escape_string(k, out);
                out.push_back(':');
                v.dump_into(out);
            }
            out.push_back('}');
        }
    }

    class Parser {
    public:
        explicit Parser(std::string_view sv) : s_(sv) {}

        bool eof() const noexcept { return pos_ >= s_.size(); }

        void skip_ws() noexcept {
            while (!eof()) {
                char c = s_[pos_];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    ++pos_;
                } else {
                    break;
                }
            }
        }

        Json parse_value(int depth) {
            if (depth > 64) {
                throw std::runtime_error("JSON nesting depth exceeded.");
            }
            skip_ws();
            if (eof()) {
                throw std::runtime_error("Unexpected end of JSON input.");
            }
            char c = s_[pos_];
            if (c == '{') return parse_object(depth + 1);
            if (c == '[') return parse_array(depth + 1);
            if (c == '"') return Json(parse_string());
            if (c == 't') {
                expect_literal("true");
                return Json(true);
            }
            if (c == 'f') {
                expect_literal("false");
                return Json(false);
            }
            if (c == 'n') {
                expect_literal("null");
                return Json(nullptr);
            }
            if (c == '-' || (c >= '0' && c <= '9')) {
                return parse_number();
            }
            throw std::runtime_error(std::string("Unexpected character in JSON: ") + c);
        }

    private:
        void expect_literal(std::string_view lit) {
            if (s_.substr(pos_, lit.size()) != lit) {
                throw std::runtime_error("Invalid JSON literal.");
            }
            pos_ += lit.size();
        }

        std::string parse_string() {
            if (eof() || s_[pos_] != '"') {
                throw std::runtime_error("Expected '\"' in JSON string.");
            }
            ++pos_;
            std::string out;
            while (!eof()) {
                char c = s_[pos_++];
                if (c == '"') {
                    return out;
                }
                if (c == '\\') {
                    if (eof()) throw std::runtime_error("Unterminated escape in JSON string.");
                    char esc = s_[pos_++];
                    switch (esc) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            if (pos_ + 4 > s_.size()) {
                                throw std::runtime_error("Invalid \\u escape in JSON string.");
                            }
                            unsigned int code = 0;
                            for (int i = 0; i < 4; ++i) {
                                char h = s_[pos_++];
                                code <<= 4;
                                if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                                else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
                                else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
                                else throw std::runtime_error("Invalid hex in \\u escape.");
                            }
                            if (code < 0x80) {
                                out.push_back(static_cast<char>(code));
                            } else if (code < 0x800) {
                                out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                            }
                            break;
                        }
                        default:
                            throw std::runtime_error("Unsupported escape in JSON string.");
                    }
                } else {
                    out.push_back(c);
                }
            }
            throw std::runtime_error("Unterminated JSON string.");
        }

        Json parse_number() {
            const std::size_t start = pos_;
            if (s_[pos_] == '-') ++pos_;
            if (eof() || s_[pos_] < '0' || s_[pos_] > '9') {
                throw std::runtime_error("Invalid JSON number.");
            }
            if (s_[pos_] == '0') {
                ++pos_;
            } else {
                while (!eof() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            }
            if (!eof() && s_[pos_] == '.') {
                ++pos_;
                if (eof() || s_[pos_] < '0' || s_[pos_] > '9') {
                    throw std::runtime_error("Invalid JSON fraction.");
                }
                while (!eof() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            }
            if (!eof() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
                ++pos_;
                if (!eof() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
                if (eof() || s_[pos_] < '0' || s_[pos_] > '9') {
                    throw std::runtime_error("Invalid JSON exponent.");
                }
                while (!eof() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            }
            std::string num_str(s_.substr(start, pos_ - start));
            char* end_ptr = nullptr;
            double val = std::strtod(num_str.c_str(), &end_ptr);
            if (!end_ptr || *end_ptr != '\0') {
                throw std::runtime_error("Failed to parse JSON number: " + num_str);
            }
            return Json(val);
        }

        Json parse_array(int depth) {
            ++pos_;  // '['
            Array arr;
            skip_ws();
            if (!eof() && s_[pos_] == ']') {
                ++pos_;
                return Json(std::move(arr));
            }
            while (true) {
                arr.push_back(parse_value(depth));
                skip_ws();
                if (eof()) throw std::runtime_error("Unterminated JSON array.");
                if (s_[pos_] == ']') {
                    ++pos_;
                    return Json(std::move(arr));
                }
                if (s_[pos_] != ',') {
                    throw std::runtime_error("Expected ',' or ']' in JSON array.");
                }
                ++pos_;
            }
        }

        Json parse_object(int depth) {
            ++pos_;  // '{'
            Object obj;
            skip_ws();
            if (!eof() && s_[pos_] == '}') {
                ++pos_;
                return Json(std::move(obj));
            }
            while (true) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                if (eof() || s_[pos_] != ':') {
                    throw std::runtime_error("Expected ':' in JSON object.");
                }
                ++pos_;
                Json val = parse_value(depth);
                obj.insert_or_assign(std::move(key), std::move(val));
                skip_ws();
                if (eof()) throw std::runtime_error("Unterminated JSON object.");
                if (s_[pos_] == '}') {
                    ++pos_;
                    return Json(std::move(obj));
                }
                if (s_[pos_] != ',') {
                    throw std::runtime_error("Expected ',' or '}' in JSON object.");
                }
                ++pos_;
            }
        }

        std::string_view s_;
        std::size_t pos_ = 0;
    };

    Value value_;
};

}  // namespace sdif
