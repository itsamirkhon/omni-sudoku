#include "core/json.hpp"
#include "core/ops.hpp"
#include "diffusion/rules.hpp"
#include "diffusion/samplers.hpp"
#include "model/sudoku_dit.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace sdif;
namespace fs = std::filesystem;

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_signal(int) {
    g_stop_requested = 1;
}

struct ServerState {
    std::optional<SudokuDiT> masked_model;
    std::optional<SudokuDiT> continuous_model;
    fs::path web_dir_canonical;
    bool has_web_dir = false;
    std::string llm_url = "https://generativelanguage.googleapis.com/v1beta/openai";
    std::string llm_model = "gemini-2.5-flash";
    std::string llm_api_key;
    mutable std::mutex inference_mutex;
    mutable std::mutex conn_mutex;
    mutable std::condition_variable conn_cv;
    mutable std::atomic<int> active_connections{0};
};

struct HttpRequest {
    std::string method;
    std::string target;
    std::string body;
};

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (std::size_t i = 0; i < sv.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(sv[i]);
        out[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
    }
    return out;
}

bool send_all(int fd, const char* data, std::size_t len) {
    std::size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

void send_http_response(
    int fd,
    int status_code,
    const std::string& status_text,
    const std::string& content_type,
    const std::string& body
) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << ' ' << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "X-Content-Type-Options: nosniff\r\n"
        << "Cache-Control: no-cache\r\n"
        << "Connection: close\r\n\r\n";
    const std::string header = oss.str();
    if (send_all(fd, header.data(), header.size()) && !body.empty()) {
        send_all(fd, body.data(), body.size());
    }
}

void send_json(int fd, int status_code, const std::string& status_text, const Json& payload) {
    send_http_response(fd, status_code, status_text, "application/json; charset=utf-8", payload.dump());
}

void send_json_error(int fd, int status_code, const std::string& status_text, const std::string& msg) {
    Json err = Json::Object{};
    err["error"] = msg;
    send_json(fd, status_code, status_text, err);
}

enum class HttpReadStatus {
    Ok,
    Closed,
    BadRequest,
    PayloadTooLarge,
};

HttpReadStatus read_http_request(int fd, HttpRequest& req) {
    constexpr std::size_t kMaxHeaderBytes = 16384;
    constexpr std::size_t kMaxBodyBytes = 1024 * 1024;

    std::string buf;
    buf.reserve(4096);
    char chunk[4096];

    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0) {
            return buf.empty() ? HttpReadStatus::Closed : HttpReadStatus::BadRequest;
        }
        buf.append(chunk, static_cast<std::size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > kMaxHeaderBytes && header_end == std::string::npos) {
            return HttpReadStatus::BadRequest;
        }
    }

    const std::string header_part = buf.substr(0, header_end);
    std::istringstream hss(header_part);
    std::string request_line;
    if (!std::getline(hss, request_line)) return HttpReadStatus::BadRequest;
    if (!request_line.empty() && request_line.back() == '\r') request_line.pop_back();

    std::istringstream rl(request_line);
    std::string version;
    if (!(rl >> req.method >> req.target >> version)) return HttpReadStatus::BadRequest;

    std::size_t content_length = 0;
    bool seen_content_length = false;
    std::string hline;
    while (std::getline(hss, hline)) {
        if (!hline.empty() && hline.back() == '\r') hline.pop_back();
        const std::size_t colon = hline.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = to_lower_ascii(std::string_view(hline).substr(0, colon));
        if (key == "content-length") {
            std::string_view val = std::string_view(hline).substr(colon + 1);
            while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
            while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1);
            if (val.empty()) return HttpReadStatus::BadRequest;
            std::size_t parsed = 0;
            for (char ch : val) {
                if (ch < '0' || ch > '9') {
                    return HttpReadStatus::BadRequest;
                }
                const std::size_t digit = static_cast<std::size_t>(ch - '0');
                if (parsed > (kMaxBodyBytes - digit) / 10) {
                    return HttpReadStatus::PayloadTooLarge;
                }
                parsed = parsed * 10 + digit;
            }
            if (seen_content_length && parsed != content_length) {
                return HttpReadStatus::BadRequest;
            }
            content_length = parsed;
            seen_content_length = true;
        }
    }

    if (content_length > kMaxBodyBytes) return HttpReadStatus::PayloadTooLarge;

    const std::size_t body_start = header_end + 4;
    req.body = buf.substr(body_start);
    while (req.body.size() < content_length) {
        const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0) return HttpReadStatus::BadRequest;
        req.body.append(chunk, static_cast<std::size_t>(n));
    }
    if (req.body.size() > content_length) {
        req.body.resize(content_length);
    }
    return HttpReadStatus::Ok;
}

Json conflicts_to_json(const std::vector<RuleConflict>& conflicts) {
    Json::Array arr;
    arr.reserve(conflicts.size());
    for (const auto& c : conflicts) {
        Json item = Json::Object{};
        item["rule_id"] = c.rule_id;
        item["channel"] = c.channel;
        item["cells"] = Json::Array{c.cells[0], c.cells[1]};
        item["digit"] = c.digit;
        item["description"] = c.description;
        item["message"] = c.description;
        arr.push_back(std::move(item));
    }
    return Json(std::move(arr));
}

Json solve_result_to_json(
    const std::string& model_name,
    const SampleResult& res,
    const std::string& exact_ref
) {
    const std::string sol_str = grid_to_string(res.solution);
    Json obj = Json::Object{};
    obj["model"] = model_name;
    obj["solution"] = sol_str;
    obj["valid"] = res.valid;
    obj["exact_reference"] = exact_ref;
    obj["matches_reference"] = (!exact_ref.empty() && sol_str == exact_ref);
    obj["total_ms"] = res.total_ms;
    obj["ms_per_step"] = res.ms_per_step;
    obj["conflicts"] = conflicts_to_json(res.conflicts);

    Json::Array traj;
    traj.reserve(res.trajectory.size());
    for (const auto& step : res.trajectory) {
        Json st = Json::Object{};
        st["step"] = step.step;
        st["t"] = step.t;
        st["grid"] = step.grid;

        Json::Array newly;
        newly.reserve(step.newly_unmasked.size());
        for (int idx : step.newly_unmasked) newly.emplace_back(idx);
        st["newly_unmasked"] = std::move(newly);

        Json::Array conf;
        conf.reserve(81);
        Json::Array ent;
        ent.reserve(81);
        Json::Array probs;
        probs.reserve(81);
        for (int i = 0; i < 81; ++i) {
            conf.emplace_back(step.confidence[static_cast<std::size_t>(i)]);
            ent.emplace_back(step.entropy[static_cast<std::size_t>(i)]);
            Json::Array cell_p;
            cell_p.reserve(9);
            for (int d = 0; d < 9; ++d) {
                cell_p.emplace_back(step.probs[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)]);
            }
            probs.emplace_back(std::move(cell_p));
        }
        st["confidence"] = std::move(conf);
        st["entropy"] = std::move(ent);
        st["probs"] = std::move(probs);
        st["conflicts_count"] = step.conflicts_count;
        st["step_ms"] = step.step_ms;
        traj.push_back(std::move(st));
    }
    obj["trajectory"] = std::move(traj);
    return obj;
}

RuleMask parse_request_rules(const Json& req) {
    if (req.contains("rules")) {
        const auto& r = req.at("rules");
        if (r.is_array()) {
            std::vector<std::string> names;
            names.reserve(r.as_array().size());
            for (const auto& item : r.as_array()) names.push_back(item.as_string());
            return parse_rule_names(names);
        }
        if (r.is_string()) {
            return parse_rule_key(r.as_string());
        }
    }
    return RuleMask{1, 0, 0, 0, 0};
}

Json handle_api_info(const ServerState& st) {
    auto model_meta = [](const std::optional<SudokuDiT>& m) -> Json {
        Json obj = Json::Object{};
        if (!m.has_value()) {
            obj["loaded"] = false;
            return obj;
        }
        const auto& cfg = m->config();
        obj["loaded"] = true;
        obj["d_model"] = cfg.d_model;
        obj["n_layers"] = cfg.n_layers;
        obj["n_heads"] = cfg.n_heads;
        obj["d_ff"] = cfg.d_ff;
        return obj;
    };

    Json models = Json::Object{};
    models["masked"] = model_meta(st.masked_model);
    models["continuous"] = model_meta(st.continuous_model);

    Json::Array rules;
    for (const char* r : kRuleOrder) rules.emplace_back(r);

    Json llm = Json::Object{};
    llm["configured"] = !st.llm_api_key.empty();
    llm["base_url"] = st.llm_url;
    llm["model"] = st.llm_model;

    Json out = Json::Object{};
    out["models"] = std::move(models);
    out["rules"] = std::move(rules);
    out["openmp"] = has_openmp();
    out["threads"] = get_num_threads();
    out["llm"] = std::move(llm);
    return out;
}

Json handle_api_validate(const Json& req) {
    const Grid puzzle = parse_grid_string(req.at("puzzle").as_string());
    const RuleMask rule_mask = parse_request_rules(req);
    const auto clue_conflicts = find_rule_conflicts(puzzle, rule_mask);
    const ExactSolveResult exact = solve_exact(puzzle, rule_mask, 2);

    Json out = Json::Object{};
    out["valid_clues"] = exact.valid_clues;
    out["solutions_count"] = exact.solutions_count;
    if (exact.solutions_count >= 1) {
        out["exact_solution"] = grid_to_string(exact.first_solution);
    } else {
        out["exact_solution"] = nullptr;
    }
    out["conflicts"] = conflicts_to_json(clue_conflicts);
    return out;
}

Json handle_api_solve(const ServerState& st, const Json& req) {
    const Grid puzzle = parse_grid_string(req.at("puzzle").as_string());
    const RuleMask rule_mask = parse_request_rules(req);
    const std::string model_choice = req.contains("model") ? req.at("model").as_string() : "masked";
    const int steps = std::clamp(req.contains("steps") ? req.at("steps").as_int() : 32, 1, 256);
    const std::string strategy_str = req.contains("strategy") ? req.at("strategy").as_string() : "margin";
    const bool guidance = req.contains("constraint_guidance") ? req.at("constraint_guidance").as_bool() : false;
    const float temperature = req.contains("temperature") ? static_cast<float>(req.at("temperature").as_double()) : 0.0f;
    const float eta = req.contains("eta") ? static_cast<float>(req.at("eta").as_double()) : 0.0f;
    const std::uint64_t seed = req.contains("seed") ? static_cast<std::uint64_t>(req.at("seed").as_int64()) : 42;

    const ExactSolveResult exact = solve_exact(puzzle, rule_mask, 1);
    const std::string exact_ref = (exact.solutions_count >= 1) ? grid_to_string(exact.first_solution) : "";

    if (model_choice == "masked") {
        if (!st.masked_model.has_value()) {
            throw std::runtime_error("Masked model is not loaded on this server.");
        }
        MaskedSampleOptions opts;
        opts.steps = steps;
        opts.strategy = parse_unmask_strategy(strategy_str);
        opts.temperature = temperature;
        opts.constraint_guidance = guidance;
        opts.seed = seed;
        opts.record_trajectory = true;
        SampleResult res;
        {
            std::lock_guard<std::mutex> lock(st.inference_mutex);
            res = MaskedDiffusionSampler::sample(*st.masked_model, puzzle, rule_mask, opts);
        }
        return solve_result_to_json("masked", res, exact_ref);
    }
    if (model_choice == "continuous") {
        if (!st.continuous_model.has_value()) {
            throw std::runtime_error("Continuous model is not loaded on this server.");
        }
        ContinuousSampleOptions opts;
        opts.steps = steps;
        opts.eta = eta;
        opts.constraint_guidance = guidance;
        opts.seed = seed;
        opts.record_trajectory = true;
        SampleResult res;
        {
            std::lock_guard<std::mutex> lock(st.inference_mutex);
            res = ContinuousDDIMSampler::sample(*st.continuous_model, puzzle, rule_mask, opts);
        }
        return solve_result_to_json("continuous", res, exact_ref);
    }
    throw std::invalid_argument("Unknown model '" + model_choice + "' (expected 'masked' or 'continuous').");
}

Json handle_api_compare(const ServerState& st, const Json& req) {
    const Grid puzzle = parse_grid_string(req.at("puzzle").as_string());
    const RuleMask rule_mask = parse_request_rules(req);
    const int steps = std::clamp(req.contains("steps") ? req.at("steps").as_int() : 32, 1, 256);
    const std::string strategy_str = req.contains("strategy") ? req.at("strategy").as_string() : "margin";
    const bool guidance = req.contains("constraint_guidance") ? req.at("constraint_guidance").as_bool() : false;
    const float temperature = req.contains("temperature") ? static_cast<float>(req.at("temperature").as_double()) : 0.0f;
    const float eta = req.contains("eta") ? static_cast<float>(req.at("eta").as_double()) : 0.0f;
    const std::uint64_t seed = req.contains("seed") ? static_cast<std::uint64_t>(req.at("seed").as_int64()) : 42;

    const ExactSolveResult exact = solve_exact(puzzle, rule_mask, 1);
    const std::string exact_ref = (exact.solutions_count >= 1) ? grid_to_string(exact.first_solution) : "";

    Json out = Json::Object{};
    out["exact_reference"] = exact_ref;

    if (st.masked_model.has_value()) {
        MaskedSampleOptions opts;
        opts.steps = steps;
        opts.strategy = parse_unmask_strategy(strategy_str);
        opts.temperature = temperature;
        opts.constraint_guidance = guidance;
        opts.seed = seed;
        opts.record_trajectory = true;
        SampleResult res;
        {
            std::lock_guard<std::mutex> lock(st.inference_mutex);
            res = MaskedDiffusionSampler::sample(*st.masked_model, puzzle, rule_mask, opts);
        }
        out["masked"] = solve_result_to_json("masked", res, exact_ref);
    } else {
        out["masked"] = nullptr;
    }

    if (st.continuous_model.has_value()) {
        ContinuousSampleOptions opts;
        opts.steps = steps;
        opts.eta = eta;
        opts.constraint_guidance = guidance;
        opts.seed = seed;
        opts.record_trajectory = true;
        SampleResult res;
        {
            std::lock_guard<std::mutex> lock(st.inference_mutex);
            res = ContinuousDDIMSampler::sample(*st.continuous_model, puzzle, rule_mask, opts);
        }
        out["continuous"] = solve_result_to_json("continuous", res, exact_ref);
    } else {
        out["continuous"] = nullptr;
    }

    return out;
}

std::string trim_ascii(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

std::string validate_llm_base_url(std::string_view raw_url) {
    std::string url = trim_ascii(raw_url);
    if (url.empty() || url.size() > 512) {
        throw std::invalid_argument("LLM base_url must be non-empty and at most 512 characters.");
    }
    if (!url.starts_with("http://") && !url.starts_with("https://")) {
        throw std::invalid_argument("LLM base_url must start with http:// or https://.");
    }
    for (unsigned char c : url) {
        if (c <= 0x20 || c == 0x7f || c == '"' || c == '\\' || c == '`') {
            throw std::invalid_argument("LLM base_url contains invalid control or quote characters.");
        }
    }
    while (url.size() > 8 && url.back() == '/') {
        url.pop_back();
    }
    return url;
}

bool is_loopback_http_url(std::string_view url) {
    if (!url.starts_with("http://")) return false;
    std::string_view rest = url.substr(7);
    auto at_boundary = [&](std::string_view prefix) {
        if (!rest.starts_with(prefix)) return false;
        if (rest.size() == prefix.size()) return true;
        char next = rest[prefix.size()];
        return next == ':' || next == '/';
    };
    return at_boundary("127.0.0.1") || at_boundary("localhost") || at_boundary("[::1]");
}

std::string validate_single_line_token(std::string_view raw, const char* label, bool strict_header) {
    std::string val = trim_ascii(raw);
    for (unsigned char c : val) {
        if (c < 0x20 || c == 0x7f) {
            throw std::invalid_argument(std::string(label) + " contains invalid control characters.");
        }
        if (strict_header && (c == '"' || c == '\\')) {
            throw std::invalid_argument(std::string(label) + " contains unsupported quote or backslash characters.");
        }
    }
    return val;
}

std::string build_chat_completions_url(const std::string& base_url) {
    if (base_url.ends_with("/chat/completions")) {
        return base_url;
    }
    return base_url + "/chat/completions";
}

std::string build_sudoku_llm_prompt(const Grid& puzzle, const RuleMask& mask) {
    std::ostringstream oss;
    oss << "Solve this 9x9 Sudoku puzzle.\n\nActive rules:\n"
        << "- Classic: Every row, column, and 3x3 box contains digits 1-9 without repetition.\n";
    if (mask[1]) {
        oss << "- Diagonal (X-Sudoku): Both main diagonals (r==c and r+c==8) also contain 1-9 without repetition.\n";
    }
    if (mask[2]) {
        oss << "- Anti-King: Orthogonally or diagonally adjacent cells (chess king move) cannot share a digit.\n";
    }
    if (mask[3]) {
        oss << "- Anti-Knight: Cells separated by a chess knight move cannot share a digit.\n";
    }
    if (mask[4]) {
        oss << "- Hyper-Sudoku (Windoku): The 4 shaded 3x3 windows at rows/cols (1..3,1..3), (1..3,5..7), "
               "(5..7,1..3), and (5..7,5..7) (0-indexed) each contain 1-9 without repetition.\n";
    }

    oss << "\nPuzzle ('.' denotes an empty cell):\n";
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            const int v = puzzle[static_cast<std::size_t>(r * 9 + c)];
            oss << (v == 0 ? '.' : static_cast<char>('0' + v));
            if (c == 2 || c == 5) oss << " | ";
            else if (c < 8) oss << ' ';
        }
        oss << '\n';
        if (r == 2 || r == 5) {
            oss << "------+-------+------\n";
        }
    }
    oss << "\nRow-major 81-char string ('0' for empty): " << grid_to_string(puzzle) << "\n\n"
        << "Output ONLY the final solved 81-character digit string (digits 1-9, row-major, no spaces) "
           "inside a final ``` block.";
    return oss.str();
}

bool try_parse_81_digits(std::string_view candidate, Grid& out_grid) {
    if (candidate.size() != 81) return false;
    try {
        out_grid = parse_grid_string(candidate);
        return true;
    } catch (...) {
        return false;
    }
}

bool extract_grid_from_llm_text(std::string_view text, Grid& out_grid) {
    auto is_grid_char = [](char c) { return (c >= '0' && c <= '9') || c == '.'; };

    // 1. Check fenced ```...``` blocks from last to first.
    std::vector<std::string_view> blocks;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t start = text.find("```", pos);
        if (start == std::string_view::npos) break;
        const std::size_t nl = text.find('\n', start + 3);
        const std::size_t body_start = (nl == std::string_view::npos) ? (start + 3) : (nl + 1);
        const std::size_t end = text.find("```", body_start);
        if (end == std::string_view::npos) break;
        blocks.push_back(text.substr(body_start, end - body_start));
        pos = end + 3;
    }
    for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
        std::string digits;
        digits.reserve(81);
        for (char c : *it) {
            if (is_grid_char(c)) digits.push_back(c);
        }
        if (try_parse_81_digits(digits, out_grid)) return true;
    }

    // 2. Check for 9 consecutive lines each containing 9 grid characters.
    std::vector<std::string> row_digits;
    {
        std::size_t line_start = 0;
        while (line_start <= text.size()) {
            const std::size_t line_end = text.find('\n', line_start);
            const std::string_view line = (line_end == std::string_view::npos)
                ? text.substr(line_start)
                : text.substr(line_start, line_end - line_start);
            std::string cleaned;
            for (char c : line) {
                if (is_grid_char(c)) cleaned.push_back(c);
            }
            if (cleaned.size() == 9) {
                row_digits.push_back(std::move(cleaned));
            } else if (!cleaned.empty()) {
                row_digits.clear();
            }
            if (line_end == std::string_view::npos) break;
            line_start = line_end + 1;
        }
        if (row_digits.size() >= 9) {
            std::string combined;
            combined.reserve(81);
            for (std::size_t i = row_digits.size() - 9; i < row_digits.size(); ++i) {
                combined += row_digits[i];
            }
            if (try_parse_81_digits(combined, out_grid)) return true;
        }
    }

    // 3. Last contiguous 81-char run of [0-9.].
    std::size_t run = 0;
    std::size_t best_end = std::string_view::npos;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (is_grid_char(text[i])) {
            ++run;
            if (run >= 81) best_end = i + 1;
        } else {
            run = 0;
        }
    }
    if (best_end != std::string_view::npos) {
        if (try_parse_81_digits(text.substr(best_end - 81, 81), out_grid)) return true;
    }

    // 4. Last non-empty line stripped to grid chars.
    std::size_t end_pos = text.size();
    while (end_pos > 0) {
        const std::size_t prev_nl = text.rfind('\n', end_pos - 1);
        const std::size_t line_start = (prev_nl == std::string_view::npos) ? 0 : (prev_nl + 1);
        const std::string_view line = text.substr(line_start, end_pos - line_start);
        if (!trim_ascii(line).empty()) {
            std::string digits;
            for (char c : line) {
                if (is_grid_char(c)) digits.push_back(c);
            }
            if (try_parse_81_digits(digits, out_grid)) return true;
            break;
        }
        if (prev_nl == std::string_view::npos) break;
        end_pos = prev_nl;
    }

    return false;
}

struct TempCurlConfig {
    std::string path;
    ~TempCurlConfig() {
        if (!path.empty()) {
            ::unlink(path.c_str());
        }
    }
};

std::string run_curl_post(
    const std::string& endpoint_url,
    const std::string& api_key,
    const std::string& payload_json,
    long& http_status_out
) {
    TempCurlConfig cfg;
    if (!api_key.empty()) {
        char tmpl[] = "/tmp/sdif_curl_hdr_XXXXXX";
        const int cfg_fd = ::mkstemp(tmpl);
        if (cfg_fd < 0) {
            throw std::runtime_error("Failed to create temporary curl auth header file.");
        }
        ::fchmod(cfg_fd, 0600);
        cfg.path = tmpl;
        const std::string line = "header = \"Authorization: Bearer " + api_key + "\"\n";
        std::size_t written = 0;
        while (written < line.size()) {
            const ssize_t n = ::write(cfg_fd, line.data() + written, line.size() - written);
            if (n < 0) {
                if (errno == EINTR) continue;
                ::close(cfg_fd);
                throw std::runtime_error("Failed to write temporary curl auth header file.");
            }
            written += static_cast<std::size_t>(n);
        }
        ::close(cfg_fd);
    }

    int in_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    if (::pipe(in_pipe) != 0) {
        throw std::runtime_error("Failed to create stdin pipe for curl.");
    }
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        throw std::runtime_error("Failed to create stdout pipe for curl.");
    }

    std::vector<const char*> argv;
    argv.reserve(18);
    argv.push_back("/usr/bin/curl");
    argv.push_back("-sS");
    argv.push_back("--max-time");
    argv.push_back("120");
    argv.push_back("--connect-timeout");
    argv.push_back("10");
    argv.push_back("-w");
    argv.push_back("\n%{http_code}");
    argv.push_back("--noproxy");
    argv.push_back("127.0.0.1,localhost,[::1]");
    argv.push_back("-X");
    argv.push_back("POST");
    argv.push_back("-H");
    argv.push_back("Content-Type: application/json");
    if (!cfg.path.empty()) {
        argv.push_back("-K");
        argv.push_back(cfg.path.c_str());
    }
    argv.push_back("-d");
    argv.push_back("@-");
    argv.push_back(endpoint_url.c_str());
    argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        throw std::runtime_error("Failed to fork curl process.");
    }

    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(out_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::execvp(argv[0], const_cast<char* const*>(argv.data()));
        ::_exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);

    std::size_t sent = 0;
    while (sent < payload_json.size()) {
        const ssize_t n = ::write(in_pipe[1], payload_json.data() + sent, payload_json.size() - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        sent += static_cast<std::size_t>(n);
    }
    ::close(in_pipe[1]);

    constexpr std::size_t kMaxCurlOutput = 2 * 1024 * 1024;
    std::string raw;
    char buf[4096];
    while (raw.size() < kMaxCurlOutput) {
        const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        const std::size_t take = std::min(static_cast<std::size_t>(n), kMaxCurlOutput - raw.size());
        raw.append(buf, take);
    }
    ::close(out_pipe[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        throw std::runtime_error(
            "curl failed (exit " + std::to_string(code) + "): " + trim_ascii(raw.substr(0, 400))
        );
    }

    const std::size_t last_nl = raw.rfind('\n');
    if (last_nl == std::string::npos) {
        http_status_out = 0;
        return raw;
    }
    try {
        http_status_out = std::stol(trim_ascii(std::string_view(raw).substr(last_nl + 1)));
    } catch (...) {
        http_status_out = 0;
    }
    return raw.substr(0, last_nl);
}

std::string extract_llm_message_content(const Json& resp, std::string& raw_display_out) {
    if (resp.contains("error") && !resp.at("error").is_null()) {
        const Json& err = resp.at("error");
        if (err.is_object() && err.contains("message") && err.at("message").is_string()) {
            throw std::runtime_error("LLM API error: " + err.at("message").as_string());
        }
        throw std::runtime_error("LLM API error: " + err.dump());
    }
    if (!resp.contains("choices") || !resp.at("choices").is_array() || resp.at("choices").as_array().empty()) {
        throw std::runtime_error("LLM response missing choices[0].");
    }
    const Json& choice = resp.at("choices").as_array().front();
    if (!choice.contains("message") || !choice.at("message").is_object()) {
        throw std::runtime_error("LLM response missing choices[0].message.");
    }
    const Json& msg = choice.at("message");
    std::string final_content;
    if (msg.contains("content") && !msg.at("content").is_null()) {
        const Json& content = msg.at("content");
        if (content.is_string()) {
            final_content = content.as_string();
        } else if (content.is_array()) {
            for (const auto& part : content.as_array()) {
                if (part.is_object() && part.contains("text") && part.at("text").is_string()) {
                    if (!final_content.empty()) final_content.push_back('\n');
                    final_content += part.at("text").as_string();
                }
            }
        }
    }
    if (!trim_ascii(final_content).empty()) {
        raw_display_out = final_content;
        return final_content;
    }

    std::string reasoning;
    if (msg.contains("reasoning") && msg.at("reasoning").is_string()) {
        reasoning = msg.at("reasoning").as_string();
    } else if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
        reasoning = msg.at("reasoning_content").as_string();
    }
    const std::string fr =
        (choice.contains("finish_reason") && choice.at("finish_reason").is_string())
            ? choice.at("finish_reason").as_string()
            : "unknown";
    if (!reasoning.empty()) {
        raw_display_out = "[No final content; finish_reason=" + fr + "]\n" + reasoning;
    } else {
        raw_display_out = "[Empty model content; finish_reason=" + fr + "]";
    }
    return "";
}

Json handle_api_llm(const ServerState& st, const Json& req) {
    const Grid puzzle = parse_grid_string(req.at("puzzle").as_string());
    const RuleMask rule_mask = parse_request_rules(req);

    const std::string raw_base_url =
        (req.contains("base_url") && req.at("base_url").is_string() && !trim_ascii(req.at("base_url").as_string()).empty())
            ? req.at("base_url").as_string()
            : st.llm_url;
    const std::string base_url = validate_llm_base_url(raw_base_url);

    const std::string raw_model =
        (req.contains("model") && req.at("model").is_string() && !trim_ascii(req.at("model").as_string()).empty())
            ? req.at("model").as_string()
            : st.llm_model;
    const std::string model = validate_single_line_token(raw_model, "LLM model", false);
    if (model.empty()) {
        throw std::invalid_argument("LLM model must be non-empty.");
    }

    const std::string raw_key =
        (req.contains("api_key") && req.at("api_key").is_string() && !trim_ascii(req.at("api_key").as_string()).empty())
            ? req.at("api_key").as_string()
            : st.llm_api_key;
    const std::string api_key = validate_single_line_token(raw_key, "LLM api_key", true);
    if (api_key.empty() && !is_loopback_http_url(base_url)) {
        throw std::invalid_argument(
            "No LLM API key configured. Enter a key in the sidebar or launch with --llm-key / GEMINI_API_KEY."
        );
    }

    const std::string endpoint_url = build_chat_completions_url(base_url);
    const std::string user_prompt = build_sudoku_llm_prompt(puzzle, rule_mask);

    Json sys_msg = Json::Object{};
    sys_msg["role"] = "system";
    sys_msg["content"] = "You are a precise Sudoku constraint solver. Follow all active variant rules strictly.";

    Json usr_msg = Json::Object{};
    usr_msg["role"] = "user";
    usr_msg["content"] = user_prompt;

    Json::Array messages;
    messages.push_back(std::move(sys_msg));
    messages.push_back(std::move(usr_msg));

    Json payload = Json::Object{};
    payload["model"] = model;
    payload["temperature"] = 0.0;
    payload["max_tokens"] = 16384;
    payload["messages"] = std::move(messages);

    const auto t0 = std::chrono::steady_clock::now();
    long http_status = 0;
    const std::string resp_body = run_curl_post(endpoint_url, api_key, payload.dump(), http_status);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    Json resp_json;
    try {
        resp_json = Json::parse(resp_body);
    } catch (const std::exception& ex) {
        if (http_status >= 400 || http_status == 0) {
            throw std::runtime_error(
                "LLM HTTP " + std::to_string(http_status) + ": " + trim_ascii(resp_body.substr(0, 300))
            );
        }
        throw std::runtime_error(std::string("Invalid JSON from LLM endpoint: ") + ex.what());
    }

    if (http_status >= 400) {
        if (resp_json.contains("error") && resp_json.at("error").is_object() &&
            resp_json.at("error").contains("message") && resp_json.at("error").at("message").is_string()) {
            throw std::runtime_error(
                "LLM HTTP " + std::to_string(http_status) + ": " +
                resp_json.at("error").at("message").as_string()
            );
        }
        throw std::runtime_error(
            "LLM HTTP " + std::to_string(http_status) + ": " + trim_ascii(resp_body.substr(0, 300))
        );
    }

    std::string raw_display;
    const std::string final_content = extract_llm_message_content(resp_json, raw_display);
    Grid pred{};
    const bool parsed = !final_content.empty() && extract_grid_from_llm_text(final_content, pred);

    const ExactSolveResult exact = solve_exact(puzzle, rule_mask, 2, 500000);
    const std::string exact_ref = (exact.solutions_count >= 1) ? grid_to_string(exact.first_solution) : "";
    const bool unique_ref = (exact.solutions_count == 1);

    std::vector<RuleConflict> conflicts;
    bool clues_ok = false;
    bool complete = false;
    bool valid = false;
    std::string sol_str = grid_to_string(puzzle);

    Json::Array error_cells;
    Json cell_acc = nullptr;

    if (parsed) {
        sol_str = grid_to_string(pred);
        clues_ok = check_clues_preserved(puzzle, pred);
        conflicts = find_rule_conflicts(pred, rule_mask);
        complete = true;
        for (int v : pred) {
            if (v < 1 || v > 9) {
                complete = false;
                break;
            }
        }
        valid = complete && clues_ok && conflicts.empty();

        if (unique_ref) {
            int correct = 0;
            for (int i = 0; i < 81; ++i) {
                if (pred[static_cast<std::size_t>(i)] == exact.first_solution[static_cast<std::size_t>(i)]) {
                    ++correct;
                } else {
                    error_cells.emplace_back(i);
                }
            }
            cell_acc = static_cast<double>(correct) / 81.0;
        }
    }

    std::string clipped_raw = raw_display;
    constexpr std::size_t kMaxRawOutput = 16384;
    if (clipped_raw.size() > kMaxRawOutput) {
        clipped_raw.resize(kMaxRawOutput);
        clipped_raw += "\n... [truncated]";
    }

    Json out = Json::Object{};
    out["model"] = model;
    out["base_url"] = base_url;
    out["parsed"] = parsed;
    out["solution"] = sol_str;
    out["valid"] = valid;
    out["clues_preserved"] = clues_ok;
    out["exact_reference"] = exact_ref;
    out["matches_reference"] = (parsed && !exact_ref.empty() && sol_str == exact_ref);
    out["total_ms"] = elapsed_ms;
    out["conflicts"] = conflicts_to_json(conflicts);
    out["conflict_count"] = static_cast<int>(conflicts.size());
    out["error_cells"] = std::move(error_cells);
    out["cell_accuracy"] = cell_acc;
    out["raw_output"] = std::move(clipped_raw);
    return out;
}

std::string mime_type_for_path(const fs::path& p) {
    const std::string ext = to_lower_ascii(p.extension().string());
    if (ext == ".html" || ext == ".htm") return "text/html; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
    if (ext == ".json") return "application/json; charset=utf-8";
    if (ext == ".svg") return "image/svg+xml";
    if (ext == ".png") return "image/png";
    if (ext == ".ico") return "image/x-icon";
    return "text/plain; charset=utf-8";
}

bool path_is_within_root(const fs::path& root, const fs::path& candidate) {
    auto r_it = root.begin();
    auto c_it = candidate.begin();
    for (; r_it != root.end(); ++r_it, ++c_it) {
        if (c_it == candidate.end() || *r_it != *c_it) {
            return false;
        }
    }
    return true;
}

void serve_static_file(int fd, const ServerState& st, std::string_view raw_target) {
    if (!st.has_web_dir) {
        send_json_error(fd, 404, "Not Found", "Static web directory is not configured.");
        return;
    }

    // Strip query string
    const std::size_t qpos = raw_target.find('?');
    std::string path_str(qpos == std::string_view::npos ? raw_target : raw_target.substr(0, qpos));
    const std::string lowered = to_lower_ascii(path_str);

    // Reject traversal attempts, encoded dots/slashes, backslashes, or NUL bytes
    if (path_str.empty() || path_str[0] != '/' ||
        path_str.find("..") != std::string::npos ||
        path_str.find('\\') != std::string::npos ||
        path_str.find('\0') != std::string::npos ||
        lowered.find("%2e") != std::string::npos ||
        lowered.find("%2f") != std::string::npos ||
        lowered.find("%5c") != std::string::npos) {
        send_json_error(fd, 403, "Forbidden", "Invalid static file path.");
        return;
    }

    if (path_str == "/") {
        path_str = "/index.html";
    }

    const fs::path rel = fs::path(path_str.substr(1)).lexically_normal();
    if (rel.is_absolute() || rel.empty()) {
        send_json_error(fd, 403, "Forbidden", "Invalid static file path.");
        return;
    }

    std::error_code ec;
    const fs::path full = fs::weakly_canonical(st.web_dir_canonical / rel, ec);
    if (ec || !path_is_within_root(st.web_dir_canonical, full)) {
        send_json_error(fd, 403, "Forbidden", "Path traversal denied.");
        return;
    }
    if (!fs::exists(full, ec) || !fs::is_regular_file(full, ec)) {
        send_json_error(fd, 404, "Not Found", "File not found.");
        return;
    }

    std::ifstream ifs(full, std::ios::binary);
    if (!ifs) {
        send_json_error(fd, 500, "Internal Server Error", "Failed to read file.");
        return;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    send_http_response(fd, 200, "OK", mime_type_for_path(full), oss.str());
}

void handle_connection(int client_fd, const ServerState& st) {
    timeval tv{};
    tv.tv_sec = 130;
    tv.tv_usec = 0;
    ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    HttpRequest req;
    const HttpReadStatus read_status = read_http_request(client_fd, req);
    if (read_status == HttpReadStatus::Closed) {
        return;
    }
    if (read_status == HttpReadStatus::PayloadTooLarge) {
        send_json_error(client_fd, 413, "Payload Too Large", "Request body exceeds 1 MiB limit.");
        return;
    }
    if (read_status != HttpReadStatus::Ok) {
        send_json_error(client_fd, 400, "Bad Request", "Malformed HTTP request or Content-Length.");
        return;
    }

    const std::size_t qpos = req.target.find('?');
    const std::string route = (qpos == std::string::npos) ? req.target : req.target.substr(0, qpos);

    try {
        if (req.method == "GET" && route == "/api/info") {
            send_json(client_fd, 200, "OK", handle_api_info(st));
            return;
        }
        if (req.method == "POST" && route == "/api/validate") {
            const Json body = Json::parse(req.body);
            send_json(client_fd, 200, "OK", handle_api_validate(body));
            return;
        }
        if (req.method == "POST" && route == "/api/solve") {
            const Json body = Json::parse(req.body);
            send_json(client_fd, 200, "OK", handle_api_solve(st, body));
            return;
        }
        if (req.method == "POST" && route == "/api/compare") {
            const Json body = Json::parse(req.body);
            send_json(client_fd, 200, "OK", handle_api_compare(st, body));
            return;
        }
        if (req.method == "POST" && route == "/api/llm") {
            const Json body = Json::parse(req.body);
            send_json(client_fd, 200, "OK", handle_api_llm(st, body));
            return;
        }
        if (req.method == "GET") {
            serve_static_file(client_fd, st, req.target);
            return;
        }
        send_json_error(client_fd, 405, "Method Not Allowed", "Unsupported HTTP method.");
    } catch (const std::invalid_argument& ex) {
        send_json_error(client_fd, 400, "Bad Request", ex.what());
    } catch (const std::exception& ex) {
        send_json_error(client_fd, 400, "Bad Request", ex.what());
    }
}

void print_usage() {
    std::cerr
        << "Usage:\n"
        << "  sudoku-server [--masked <masked.sdif>] [--continuous <continuous.sdif>] "
        << "[--web-dir ../05_demo] [--port 8080] "
        << "[--llm-url <url>] [--llm-model <model>] [--llm-key <key>]\n";
}

std::string read_env_nonempty(const char* name) {
    const char* val = std::getenv(name);
    if (!val) return "";
    return trim_ascii(val);
}

bool load_dotenv_file(const fs::path& path) {
    std::error_code ec;
    if (!fs::exists(path, ec) || !fs::is_regular_file(path, ec)) {
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs) {
        return false;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        std::string trimmed = trim_ascii(line);
        if (trimmed.empty() || trimmed.front() == '#') {
            continue;
        }
        if (trimmed.starts_with("export ")) {
            trimmed = trim_ascii(std::string_view(trimmed).substr(7));
        }
        const std::size_t eq = trimmed.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = trim_ascii(std::string_view(trimmed).substr(0, eq));
        if (key.empty() || key.find(' ') != std::string::npos) {
            continue;
        }
        std::string val = trim_ascii(std::string_view(trimmed).substr(eq + 1));
        if (val.size() >= 2 &&
            ((val.front() == '"' && val.back() == '"') || (val.front() == '\'' && val.back() == '\''))) {
            val = val.substr(1, val.size() - 2);
        }
        ::setenv(key.c_str(), val.c_str(), 0);
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa {};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // Do NOT set SA_RESTART so accept() wakes immediately on SIGINT/SIGTERM.
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);

    try {
        std::string masked_path;
        std::string continuous_path;
        std::string web_dir = "../05_demo";
        std::string llm_url;
        std::string llm_model;
        std::string llm_key;
        int port = 8080;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next_val = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value for flag: " + flag);
                return argv[++i];
            };
            if (arg == "--masked") masked_path = next_val(arg);
            else if (arg == "--continuous") continuous_path = next_val(arg);
            else if (arg == "--web-dir") web_dir = next_val(arg);
            else if (arg == "--port") port = std::stoi(next_val(arg));
            else if (arg == "--llm-url") llm_url = next_val(arg);
            else if (arg == "--llm-model") llm_model = next_val(arg);
            else if (arg == "--llm-key") llm_key = next_val(arg);
            else if (arg == "-h" || arg == "--help") {
                print_usage();
                return 0;
            } else {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }

        if (port < 1 || port > 65535) {
            throw std::invalid_argument("Port must be in 1..65535.");
        }

        if (!load_dotenv_file(fs::path(".env")) && !web_dir.empty()) {
            std::error_code ec;
            const fs::path web_base = fs::weakly_canonical(fs::path(web_dir), ec);
            if (!ec && web_base.has_parent_path()) {
                load_dotenv_file(web_base.parent_path() / ".env");
            }
        }

        ServerState st;
        const std::string env_llm_url = read_env_nonempty("LLM_BASE_URL");
        const std::string env_llm_model = read_env_nonempty("LLM_MODEL");

        if (!llm_key.empty()) {
            st.llm_api_key = validate_single_line_token(llm_key, "--llm-key", true);
        } else if (const std::string env_llm = read_env_nonempty("LLM_API_KEY"); !env_llm.empty()) {
            st.llm_api_key = validate_single_line_token(env_llm, "LLM_API_KEY", true);
        } else if (const std::string env_gem = read_env_nonempty("GEMINI_API_KEY"); !env_gem.empty()) {
            st.llm_api_key = validate_single_line_token(env_gem, "GEMINI_API_KEY", true);
        } else if (const std::string env_oai = read_env_nonempty("OPENAI_API_KEY"); !env_oai.empty()) {
            st.llm_api_key = validate_single_line_token(env_oai, "OPENAI_API_KEY", true);
            if (llm_url.empty() && env_llm_url.empty()) st.llm_url = "https://api.openai.com/v1";
            if (llm_model.empty() && env_llm_model.empty()) st.llm_model = "gpt-4o-mini";
        } else if (const std::string env_or = read_env_nonempty("OPENROUTER_API_KEY"); !env_or.empty()) {
            st.llm_api_key = validate_single_line_token(env_or, "OPENROUTER_API_KEY", true);
            if (llm_url.empty() && env_llm_url.empty()) st.llm_url = "https://openrouter.ai/api/v1";
            if (llm_model.empty() && env_llm_model.empty()) st.llm_model = "amazon/ergo-1.0";
        }

        if (!env_llm_url.empty()) {
            st.llm_url = validate_llm_base_url(env_llm_url);
        }
        if (!env_llm_model.empty()) {
            st.llm_model = validate_single_line_token(env_llm_model, "LLM_MODEL", false);
        }
        if (!llm_url.empty()) {
            st.llm_url = validate_llm_base_url(llm_url);
        }
        if (!llm_model.empty()) {
            st.llm_model = validate_single_line_token(llm_model, "--llm-model", false);
        }

        if (!masked_path.empty()) {
            st.masked_model = SudokuDiT::load(masked_path);
            if (st.masked_model->model_type() != ModelType::Masked) {
                throw std::runtime_error("--masked model is not a masked SudokuDiT .sdif.");
            }
        }
        if (!continuous_path.empty()) {
            st.continuous_model = SudokuDiT::load(continuous_path);
            if (st.continuous_model->model_type() != ModelType::Continuous) {
                throw std::runtime_error("--continuous model is not a continuous SudokuDiT .sdif.");
            }
        }
        if (!web_dir.empty()) {
            std::error_code ec;
            if (fs::exists(web_dir, ec) && fs::is_directory(web_dir, ec)) {
                st.web_dir_canonical = fs::canonical(web_dir, ec);
                st.has_web_dir = !ec;
            }
        }

        const int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd < 0) {
            throw std::runtime_error("Failed to create TCP socket.");
        }

        int opt = 1;
        ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<std::uint16_t>(port));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // Strictly 127.0.0.1

        if (::bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(server_fd);
            throw std::runtime_error("Failed to bind to 127.0.0.1:" + std::to_string(port));
        }
        if (::listen(server_fd, 64) < 0) {
            ::close(server_fd);
            throw std::runtime_error("Failed to listen on socket.");
        }

        std::cout << "sudoku-server listening on http://127.0.0.1:" << port
                  << " (masked=" << (st.masked_model.has_value() ? "loaded" : "none")
                  << ", continuous=" << (st.continuous_model.has_value() ? "loaded" : "none")
                  << ", llm=" << st.llm_model
                  << (st.llm_api_key.empty() ? " [no key]" : " [key set]")
                  << ", openmp=" << (has_openmp() ? "on" : "off")
                  << ", threads=" << get_num_threads() << ")\n"
                  << std::flush;

        while (!g_stop_requested) {
            sockaddr_in client_addr{};
            socklen_t client_len = sizeof(client_addr);
            const int client_fd =
                ::accept(server_fd, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
            if (client_fd < 0) {
                if (g_stop_requested) break;
                continue;
            }
            st.active_connections.fetch_add(1, std::memory_order_relaxed);
            std::thread([client_fd, &st]() {
                try {
                    handle_connection(client_fd, st);
                } catch (const std::exception& ex) {
                    send_json_error(client_fd, 500, "Internal Server Error", ex.what());
                } catch (...) {
                    send_json_error(client_fd, 500, "Internal Server Error", "Unexpected server error.");
                }
                ::close(client_fd);
                if (st.active_connections.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(st.conn_mutex);
                    st.conn_cv.notify_all();
                }
            }).detach();
        }

        ::close(server_fd);
        {
            std::unique_lock<std::mutex> lk(st.conn_mutex);
            st.conn_cv.wait(lk, [&]() {
                return st.active_connections.load(std::memory_order_acquire) == 0;
            });
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }
}
