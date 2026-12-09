#include "core/json.hpp"
#include "core/ops.hpp"
#include "diffusion/rules.hpp"
#include "diffusion/samplers.hpp"
#include "model/sudoku_dit.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace sdif;

std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool parse_bool_flag(const std::string& s) {
    if (s == "1" || s == "true" || s == "True" || s == "TRUE" || s == "yes") return true;
    if (s == "0" || s == "false" || s == "False" || s == "FALSE" || s == "no") return false;
    throw std::invalid_argument("Invalid boolean value: " + s);
}

GemmMode parse_gemm_mode(const std::string& s) {
    if (s == "optimized" || s == "blocked" || s == "blocked_omp") return GemmMode::Optimized;
    if (s == "naive") return GemmMode::Naive;
    throw std::invalid_argument("Invalid gemm mode: " + s);
}

RuleMask extract_rules_from_json(const Json& obj) {
    if (obj.contains("rules")) {
        const auto& r = obj.at("rules");
        if (r.is_array()) {
            std::vector<std::string> names;
            names.reserve(r.as_array().size());
            for (const auto& item : r.as_array()) {
                names.push_back(item.as_string());
            }
            return parse_rule_names(names);
        }
        if (r.is_string()) {
            return parse_rule_key(r.as_string());
        }
    }
    if (obj.contains("rule_key") && obj.at("rule_key").is_string()) {
        return parse_rule_key(obj.at("rule_key").as_string());
    }
    return RuleMask{1, 0, 0, 0, 0};
}

int run_batch(
    const SudokuDiT& model,
    int default_steps,
    UnmaskStrategy default_strategy,
    bool default_guidance,
    float default_temp,
    float default_eta,
    std::uint64_t default_seed,
    GemmMode gemm_mode
) {
    std::string line;
    std::uint64_t line_idx = 0;
    while (std::getline(std::cin, line)) {
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        const std::size_t last = line.find_last_not_of(" \t\r\n");
        const std::string trimmed = line.substr(first, last - first + 1);

        Json id_val(nullptr);
        Grid puzzle{};
        RuleMask rule_mask{1, 0, 0, 0, 0};
        int steps = default_steps;
        UnmaskStrategy strategy = default_strategy;
        bool guidance = default_guidance;
        float temp = default_temp;
        float eta = default_eta;
        std::uint64_t seed = default_seed + line_idx;

        if (trimmed[0] == '{') {
            Json req = Json::parse(trimmed);
            if (req.contains("id")) {
                id_val = req.at("id");
            } else {
                id_val = Json(static_cast<std::int64_t>(line_idx));
            }
            puzzle = parse_grid_string(req.at("puzzle").as_string());
            rule_mask = extract_rules_from_json(req);
            if (req.contains("steps")) steps = req.at("steps").as_int();
            if (req.contains("strategy")) strategy = parse_unmask_strategy(req.at("strategy").as_string());
            if (req.contains("constraint_guidance")) guidance = req.at("constraint_guidance").as_bool();
            if (req.contains("temperature")) temp = static_cast<float>(req.at("temperature").as_double());
            if (req.contains("eta")) eta = static_cast<float>(req.at("eta").as_double());
            if (req.contains("seed")) seed = static_cast<std::uint64_t>(req.at("seed").as_int64());
        } else {
            id_val = Json(static_cast<std::int64_t>(line_idx));
            puzzle = parse_grid_string(trimmed);
        }

        SampleResult res;
        if (model.model_type() == ModelType::Masked) {
            MaskedSampleOptions opts;
            opts.steps = steps;
            opts.strategy = strategy;
            opts.temperature = temp;
            opts.constraint_guidance = guidance;
            opts.seed = seed;
            opts.record_trajectory = false;
            opts.gemm_mode = gemm_mode;
            res = MaskedDiffusionSampler::sample(model, puzzle, rule_mask, opts);
        } else {
            ContinuousSampleOptions opts;
            opts.steps = steps;
            opts.eta = eta;
            opts.constraint_guidance = guidance;
            opts.seed = seed;
            opts.record_trajectory = false;
            opts.gemm_mode = gemm_mode;
            res = ContinuousDDIMSampler::sample(model, puzzle, rule_mask, opts);
        }

        Json out = Json::Object{};
        out["id"] = id_val;
        out["solution"] = grid_to_string(res.solution);
        out["latency_ms"] = res.total_ms;
        out["valid"] = res.valid;
        out["conflicts"] = static_cast<int>(res.conflicts.size());
        std::cout << out.dump() << '\n' << std::flush;
        ++line_idx;
    }
    return 0;
}

int run_parity(
    const SudokuDiT& model,
    const std::string& fixture_path,
    double tol,
    GemmMode gemm_mode
) {
    const Json fx = Json::parse(read_file_text(fixture_path));
    const std::string fx_type = fx.at("model_type").as_string();
    const std::string model_type = model_type_name(model.model_type());
    if (fx_type != model_type) {
        throw std::runtime_error(
            "Model type mismatch: .sdif is '" + model_type + "', fixture is '" + fx_type + "'."
        );
    }

    const auto& rm_arr = fx.at("rule_mask").as_array();
    if (rm_arr.size() != 5) {
        throw std::runtime_error("Fixture rule_mask must have length 5.");
    }
    RuleMask rule_mask{};
    for (std::size_t i = 0; i < 5; ++i) {
        rule_mask[i] = static_cast<std::uint8_t>(rm_arr[i].as_int() != 0 ? 1 : 0);
    }

    const float t = static_cast<float>(fx.at("t").as_double());
    std::array<float, kNumCells * kNumDigits> logits{};

    if (model.model_type() == ModelType::Masked) {
        const auto& x_arr = fx.at("x_input").as_array();
        if (x_arr.size() != kNumCells) {
            throw std::runtime_error("Masked fixture x_input must have length 81.");
        }
        Grid tokens{};
        for (std::size_t i = 0; i < kNumCells; ++i) {
            tokens[i] = x_arr[i].as_int();
        }
        logits = model.forward_masked(tokens, t, rule_mask, gemm_mode);
    } else {
        const auto& x_arr = fx.at("x_input").as_array();
        if (x_arr.size() != kNumCells) {
            throw std::runtime_error("Continuous fixture x_input must have 81 rows.");
        }
        std::array<float, kNumCells * kContinuousInputDim> x_in{};
        for (std::size_t i = 0; i < kNumCells; ++i) {
            const auto& row = x_arr[i].as_array();
            if (row.size() != kContinuousInputDim) {
                throw std::runtime_error("Continuous fixture x_input row must have length 19.");
            }
            for (std::size_t j = 0; j < kContinuousInputDim; ++j) {
                x_in[i * kContinuousInputDim + j] = static_cast<float>(row[j].as_double());
            }
        }
        logits = model.forward_continuous(x_in.data(), t, rule_mask, gemm_mode);
    }

    const auto& ref_logits = fx.at("logits").as_array();
    if (ref_logits.size() != kNumCells) {
        throw std::runtime_error("Fixture logits must have 81 rows.");
    }

    double max_abs_diff = 0.0;
    double sum_abs_diff = 0.0;
    for (std::size_t i = 0; i < kNumCells; ++i) {
        const auto& row = ref_logits[i].as_array();
        if (row.size() != kNumDigits) {
            throw std::runtime_error("Fixture logits row must have length 9.");
        }
        for (std::size_t d = 0; d < kNumDigits; ++d) {
            const double diff = std::fabs(
                static_cast<double>(logits[i * kNumDigits + d]) - row[d].as_double()
            );
            if (diff > max_abs_diff) max_abs_diff = diff;
            sum_abs_diff += diff;
        }
    }
    const double mean_abs_diff = sum_abs_diff / static_cast<double>(kNumCells * kNumDigits);
    const bool passed = max_abs_diff < tol;

    Json out = Json::Object{};
    out["model_type"] = model_type;
    out["max_abs_diff"] = max_abs_diff;
    out["mean_abs_diff"] = mean_abs_diff;
    out["tol"] = tol;
    out["passed"] = passed;
    std::cout << out.dump() << '\n';
    return passed ? 0 : 1;
}

int run_bench(
    const SudokuDiT& model,
    int iters,
    int steps,
    int warmup,
    std::uint64_t seed
) {
    using Clock = std::chrono::steady_clock;

    const Grid puzzle = parse_grid_string(
        "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
    );
    const RuleMask rule_mask{1, 0, 0, 0, 0};

    std::array<float, kNumCells * kContinuousInputDim> cont_in{};
    cont_in.fill(0.1f);
    std::array<float, kNumCells * kNumDigits> logits{};
    ForwardWorkspace ws;

    auto bench_mode = [&](GemmMode mode) -> Json {
        const int mode_warmup = (mode == GemmMode::Naive) ? std::min(warmup, 1) : warmup;
        for (int w = 0; w < mode_warmup; ++w) {
            if (model.model_type() == ModelType::Masked) {
                model.forward_masked(puzzle.data(), 0.5f, rule_mask, logits.data(), ws, mode);
            } else {
                model.forward_continuous(cont_in.data(), 0.5f, rule_mask, logits.data(), ws, mode);
            }
        }

        // Measure 1 forward pass first so large naive models cap iteration counts cleanly.
        const auto probe_t0 = Clock::now();
        if (model.model_type() == ModelType::Masked) {
            model.forward_masked(puzzle.data(), 0.5f, rule_mask, logits.data(), ws, mode);
        } else {
            model.forward_continuous(cont_in.data(), 0.5f, rule_mask, logits.data(), ws, mode);
        }
        const double probe_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - probe_t0).count();

        const bool slow_naive = (mode == GemmMode::Naive) && (probe_ms > 50.0);
        const int fwd_iters = slow_naive ? std::min(iters, 3) : iters;
        const int solve_iters = slow_naive ? 1 : std::max(1, iters);

        const auto f_t0 = Clock::now();
        for (int i = 0; i < fwd_iters; ++i) {
            if (model.model_type() == ModelType::Masked) {
                model.forward_masked(puzzle.data(), 0.5f, rule_mask, logits.data(), ws, mode);
            } else {
                model.forward_continuous(cont_in.data(), 0.5f, rule_mask, logits.data(), ws, mode);
            }
        }
        const double forward_total_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - f_t0).count();
        const double forward_ms = forward_total_ms / static_cast<double>(fwd_iters);

        // Benchmark full solve
        const auto s_t0 = Clock::now();
        for (int i = 0; i < solve_iters; ++i) {
            if (model.model_type() == ModelType::Masked) {
                MaskedSampleOptions opts;
                opts.steps = steps;
                opts.seed = seed + static_cast<std::uint64_t>(i);
                opts.gemm_mode = mode;
                (void)MaskedDiffusionSampler::sample(model, puzzle, rule_mask, opts);
            } else {
                ContinuousSampleOptions opts;
                opts.steps = steps;
                opts.seed = seed + static_cast<std::uint64_t>(i);
                opts.gemm_mode = mode;
                (void)ContinuousDDIMSampler::sample(model, puzzle, rule_mask, opts);
            }
        }
        const double solve_total_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - s_t0).count();
        const double solve_ms = solve_total_ms / static_cast<double>(solve_iters);
        const double pps = (solve_ms > 0.0) ? (1000.0 / solve_ms) : 0.0;

        Json obj = Json::Object{};
        obj["forward_ms"] = forward_ms;
        obj["solve_ms"] = solve_ms;
        obj["puzzles_per_sec"] = pps;
        obj["fwd_iters"] = fwd_iters;
        obj["solve_iters"] = solve_iters;
        return obj;
    };

    const Json naive_res = bench_mode(GemmMode::Naive);
    const Json opt_res = bench_mode(GemmMode::Optimized);

    const double speedup_fwd =
        (opt_res.at("forward_ms").as_double() > 0.0)
            ? naive_res.at("forward_ms").as_double() / opt_res.at("forward_ms").as_double()
            : 1.0;
    const double speedup_solve =
        (opt_res.at("solve_ms").as_double() > 0.0)
            ? naive_res.at("solve_ms").as_double() / opt_res.at("solve_ms").as_double()
            : 1.0;

    const auto& cfg = model.config();
    Json out = Json::Object{};
    out["model_type"] = model_type_name(cfg.model_type);
    out["d_model"] = cfg.d_model;
    out["n_heads"] = cfg.n_heads;
    out["n_layers"] = cfg.n_layers;
    out["d_ff"] = cfg.d_ff;
    out["steps"] = steps;
    out["iters"] = iters;
    out["openmp"] = has_openmp();
    out["threads"] = get_num_threads();
    out["naive"] = naive_res;
    out["optimized"] = opt_res;
    out["speedup_forward"] = speedup_fwd;
    out["speedup_solve"] = speedup_solve;
    std::cout << out.dump() << '\n';
    return 0;
}

void print_usage() {
    std::cerr
        << "Usage:\n"
        << "  sudoku-cli --mode batch  --model <path.sdif> [--steps 32] [--strategy margin] [--guidance 0|1] [--temperature 0.0] [--eta 0.0] [--seed 42] [--gemm optimized|naive]\n"
        << "  sudoku-cli --mode parity --model <path.sdif> --fixture <parity_fixture.json> [--tol 1e-4] [--gemm optimized|naive]\n"
        << "  sudoku-cli --mode bench  --model <path.sdif> [--iters 20] [--steps 32] [--warmup 3] [--seed 42]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode;
        std::string model_path;
        std::string fixture_path;
        int steps = 32;
        int iters = 20;
        int warmup = 3;
        double tol = 1e-4;
        std::string strategy_str = "margin";
        bool guidance = false;
        float temperature = 0.0f;
        float eta = 0.0f;
        std::uint64_t seed = 42;
        GemmMode gemm_mode = GemmMode::Optimized;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next_val = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("Missing value for flag: " + flag);
                }
                return argv[++i];
            };
            if (arg == "--mode") mode = next_val(arg);
            else if (arg == "--model") model_path = next_val(arg);
            else if (arg == "--fixture") fixture_path = next_val(arg);
            else if (arg == "--steps") steps = std::stoi(next_val(arg));
            else if (arg == "--iters") iters = std::stoi(next_val(arg));
            else if (arg == "--warmup") warmup = std::stoi(next_val(arg));
            else if (arg == "--tol") tol = std::stod(next_val(arg));
            else if (arg == "--strategy") strategy_str = next_val(arg);
            else if (arg == "--guidance" || arg == "--constraint-guidance") guidance = parse_bool_flag(next_val(arg));
            else if (arg == "--temperature") temperature = std::stof(next_val(arg));
            else if (arg == "--eta") eta = std::stof(next_val(arg));
            else if (arg == "--seed") seed = std::stoull(next_val(arg));
            else if (arg == "--gemm") gemm_mode = parse_gemm_mode(next_val(arg));
            else if (arg == "-h" || arg == "--help") {
                print_usage();
                return 0;
            } else {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }

        if (mode.empty() || model_path.empty()) {
            print_usage();
            return 2;
        }

        const SudokuDiT model = SudokuDiT::load(model_path);

        if (mode == "batch") {
            return run_batch(
                model,
                steps,
                parse_unmask_strategy(strategy_str),
                guidance,
                temperature,
                eta,
                seed,
                gemm_mode
            );
        }
        if (mode == "parity") {
            if (fixture_path.empty()) {
                throw std::invalid_argument("--mode parity requires --fixture <path>.");
            }
            return run_parity(model, fixture_path, tol, gemm_mode);
        }
        if (mode == "bench") {
            return run_bench(model, iters, steps, warmup, seed);
        }

        throw std::invalid_argument("Unknown --mode: " + mode);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }
}
