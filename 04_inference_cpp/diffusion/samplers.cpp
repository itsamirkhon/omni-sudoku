#include "diffusion/samplers.hpp"

#include "core/ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace sdif {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kAuxCeScale = 4.0f;

float box_muller_normal(std::mt19937_64& rng, bool& has_spare, float& spare) {
    if (has_spare) {
        has_spare = false;
        return spare;
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u1 = uni(rng);
    while (u1 <= 1e-12) {
        u1 = uni(rng);
    }
    const double u2 = uni(rng);
    const double mag = std::sqrt(-2.0 * std::log(u1));
    const double theta = 2.0 * kPi * u2;
    spare = static_cast<float>(mag * std::sin(theta));
    has_spare = true;
    return static_cast<float>(mag * std::cos(theta));
}

int sample_categorical(const float* probs, std::mt19937_64& rng) {
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    const float u = uni(rng);
    float cdf = 0.0f;
    for (int d = 0; d < 9; ++d) {
        cdf += probs[d];
        if (u <= cdf) {
            return d;
        }
    }
    return 8;
}

void fill_trajectory_probs(
    TrajectoryStep& ts,
    const float* probs_81x9,
    const Grid& puzzle
) {
    for (int i = 0; i < 81; ++i) {
        const int clue = puzzle[static_cast<std::size_t>(i)];
        if (clue > 0) {
            ts.probs[static_cast<std::size_t>(i)].fill(0.0f);
            ts.probs[static_cast<std::size_t>(i)][static_cast<std::size_t>(clue - 1)] = 1.0f;
            ts.confidence[static_cast<std::size_t>(i)] = 1.0f;
            ts.entropy[static_cast<std::size_t>(i)] = 0.0f;
        } else {
            const float* pr = probs_81x9 + static_cast<std::size_t>(i) * 9;
            float max_p = 0.0f;
            float ent = 0.0f;
            for (int d = 0; d < 9; ++d) {
                const float p = pr[d];
                ts.probs[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)] = p;
                if (p > max_p) max_p = p;
                const float clamped = std::max(p, 1e-12f);
                ent -= p * std::log(clamped);
            }
            ts.confidence[static_cast<std::size_t>(i)] = max_p;
            ts.entropy[static_cast<std::size_t>(i)] = ent;
        }
    }
}

}  // namespace

UnmaskStrategy parse_unmask_strategy(const std::string& name) {
    if (name == "margin") return UnmaskStrategy::Margin;
    if (name == "confidence") return UnmaskStrategy::Confidence;
    if (name == "entropy") return UnmaskStrategy::Entropy;
    if (name == "random") return UnmaskStrategy::Random;
    throw std::invalid_argument("Unknown unmask strategy: '" + name + "'");
}

const char* unmask_strategy_name(UnmaskStrategy s) noexcept {
    switch (s) {
        case UnmaskStrategy::Margin: return "margin";
        case UnmaskStrategy::Confidence: return "confidence";
        case UnmaskStrategy::Entropy: return "entropy";
        case UnmaskStrategy::Random: return "random";
    }
    return "margin";
}

float cosine_alpha_bar(float t, float s) noexcept {
    const float tc = std::clamp(t, 0.0f, 1.0f);
    const double f0_c = std::cos((static_cast<double>(s) / (1.0 + s)) * 0.5 * kPi);
    const double ft_c = std::cos(((static_cast<double>(tc) + s) / (1.0 + s)) * 0.5 * kPi);
    const double ab = (ft_c * ft_c) / (f0_c * f0_c);
    return static_cast<float>(std::clamp(ab, 1e-4, 0.9999));
}

SampleResult MaskedDiffusionSampler::sample(
    const SudokuDiT& model,
    const Grid& puzzle,
    const RuleMask& rule_mask,
    const MaskedSampleOptions& opts
) {
    if (opts.steps < 1) {
        throw std::invalid_argument("MaskedDiffusionSampler requires steps >= 1.");
    }
    if (opts.temperature < 0.0f) {
        throw std::invalid_argument("MaskedDiffusionSampler requires temperature >= 0.");
    }

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    Grid x = puzzle;
    int initial_blanks = 0;
    for (int i = 0; i < 81; ++i) {
        if (puzzle[static_cast<std::size_t>(i)] == 0) {
            ++initial_blanks;
        }
    }

    CompiledRuleGraph graph;
    if (opts.constraint_guidance) {
        graph = compile_rule_graph(rule_mask);
    }

    ForwardWorkspace ws;
    std::array<float, 81 * 9> logits{};
    std::array<float, 81 * 9> probs{};
    std::array<float, 81 * 9> temp_logits{};
    std::array<float, 81 * 9> temp_probs{};
    std::mt19937_64 rng(opts.seed);
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);

    SampleResult res;
    if (opts.record_trajectory) {
        res.trajectory.reserve(static_cast<std::size_t>(opts.steps));
    }

    for (int step_idx = 0; step_idx < opts.steps; ++step_idx) {
        const auto step_t0 = Clock::now();

        const float t_cur = static_cast<float>(
            std::cos(0.5 * kPi * (static_cast<double>(step_idx) / static_cast<double>(opts.steps)))
        );
        const float t_next = (step_idx == opts.steps - 1)
            ? 0.0f
            : static_cast<float>(
                  std::cos(0.5 * kPi * (static_cast<double>(step_idx + 1) / static_cast<double>(opts.steps)))
              );

        model.forward_masked(x.data(), t_cur, rule_mask, logits.data(), ws, opts.gemm_mode);

        // Optional peer constraint guidance
        if (opts.constraint_guidance) {
            for (int i = 0; i < 81; ++i) {
                std::uint16_t forbidden_mask = 0;
                for (int peer : graph.peers[static_cast<std::size_t>(i)]) {
                    const int pd = x[static_cast<std::size_t>(peer)];
                    if (pd >= 1 && pd <= 9) {
                        forbidden_mask |= static_cast<std::uint16_t>(1u << (pd - 1));
                    }
                }
                if (forbidden_mask != 0 && forbidden_mask != 0x1FFu) {
                    float* lrow = logits.data() + static_cast<std::size_t>(i) * 9;
                    for (int d = 0; d < 9; ++d) {
                        if (forbidden_mask & (1u << d)) {
                            lrow[d] = -std::numeric_limits<float>::infinity();
                        }
                    }
                }
            }
        }

        softmax_rows(logits.data(), probs.data(), 81, 9);

        std::array<int, 81> pred_digits{};
        if (opts.temperature > 0.0f) {
            for (int i = 0; i < 81; ++i) {
                const float* lrow = logits.data() + static_cast<std::size_t>(i) * 9;
                float* trow = temp_logits.data() + static_cast<std::size_t>(i) * 9;
                float max_l = -std::numeric_limits<float>::infinity();
                for (int d = 0; d < 9; ++d) {
                    if (lrow[d] > max_l) max_l = lrow[d];
                }
                for (int d = 0; d < 9; ++d) {
                    trow[d] = std::isfinite(lrow[d])
                        ? (lrow[d] - max_l) / opts.temperature
                        : -std::numeric_limits<float>::infinity();
                }
            }
            softmax_rows(temp_logits.data(), temp_probs.data(), 81, 9);
            for (int i = 0; i < 81; ++i) {
                pred_digits[static_cast<std::size_t>(i)] =
                    sample_categorical(temp_probs.data() + static_cast<std::size_t>(i) * 9, rng) + 1;
            }
        } else {
            for (int i = 0; i < 81; ++i) {
                const float* pr = probs.data() + static_cast<std::size_t>(i) * 9;
                int best_d = 0;
                float best_p = pr[0];
                for (int d = 1; d < 9; ++d) {
                    if (pr[d] > best_p) {
                        best_p = pr[d];
                        best_d = d;
                    }
                }
                pred_digits[static_cast<std::size_t>(i)] = best_d + 1;
            }
        }

        // Score masked cells
        std::vector<std::pair<float, int>> candidates;
        candidates.reserve(81);
        for (int i = 0; i < 81; ++i) {
            if (x[static_cast<std::size_t>(i)] != 0 || puzzle[static_cast<std::size_t>(i)] != 0) {
                continue;
            }
            const float* pr = probs.data() + static_cast<std::size_t>(i) * 9;
            float score = 0.0f;
            switch (opts.strategy) {
                case UnmaskStrategy::Margin: {
                    float top1 = -1.0f;
                    float top2 = -1.0f;
                    for (int d = 0; d < 9; ++d) {
                        if (pr[d] >= top1) {
                            top2 = top1;
                            top1 = pr[d];
                        } else if (pr[d] > top2) {
                            top2 = pr[d];
                        }
                    }
                    score = top1 - top2;
                    break;
                }
                case UnmaskStrategy::Confidence: {
                    float top1 = pr[0];
                    for (int d = 1; d < 9; ++d) {
                        if (pr[d] > top1) top1 = pr[d];
                    }
                    score = top1;
                    break;
                }
                case UnmaskStrategy::Entropy: {
                    float ent = 0.0f;
                    for (int d = 0; d < 9; ++d) {
                        ent -= pr[d] * std::log(std::max(pr[d], 1e-12f));
                    }
                    score = -ent;
                    break;
                }
                case UnmaskStrategy::Random: {
                    score = uni01(rng);
                    break;
                }
            }
            candidates.emplace_back(score, i);
        }

        const int n_masked = static_cast<int>(candidates.size());
        int k = 0;
        if (n_masked > 0) {
            if (step_idx == opts.steps - 1) {
                k = n_masked;
            } else {
                const int target_remain =
                    static_cast<int>(std::floor(static_cast<double>(t_next) * initial_blanks));
                k = std::clamp(n_masked - target_remain, 0, n_masked);
            }
        }

        std::vector<int> newly_unmasked;
        if (k > 0) {
            std::stable_sort(
                candidates.begin(),
                candidates.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; }
            );
            newly_unmasked.reserve(static_cast<std::size_t>(k));
            for (int c = 0; c < k; ++c) {
                const int cell = candidates[static_cast<std::size_t>(c)].second;
                x[static_cast<std::size_t>(cell)] = pred_digits[static_cast<std::size_t>(cell)];
                newly_unmasked.push_back(cell);
            }
            std::sort(newly_unmasked.begin(), newly_unmasked.end());
        }

        // Enforce clues strictly
        for (int i = 0; i < 81; ++i) {
            if (puzzle[static_cast<std::size_t>(i)] != 0) {
                x[static_cast<std::size_t>(i)] = puzzle[static_cast<std::size_t>(i)];
            }
        }

        const double step_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - step_t0).count();

        if (opts.record_trajectory) {
            TrajectoryStep ts;
            ts.step = step_idx + 1;
            ts.t = t_cur;
            ts.grid = grid_to_string(x);
            ts.newly_unmasked = std::move(newly_unmasked);
            fill_trajectory_probs(ts, probs.data(), puzzle);
            ts.conflicts_count = static_cast<int>(find_rule_conflicts(x, rule_mask).size());
            ts.step_ms = step_ms;
            res.trajectory.push_back(std::move(ts));
        }
    }

    res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    res.ms_per_step = res.total_ms / static_cast<double>(opts.steps);
    res.solution = x;
    res.conflicts = find_rule_conflicts(x, rule_mask);
    res.valid = is_valid_solution(x, rule_mask, &puzzle);
    return res;
}

SampleResult ContinuousDDIMSampler::sample(
    const SudokuDiT& model,
    const Grid& puzzle,
    const RuleMask& rule_mask,
    const ContinuousSampleOptions& opts
) {
    if (opts.steps < 1) {
        throw std::invalid_argument("ContinuousDDIMSampler requires steps >= 1.");
    }
    if (opts.eta < 0.0f) {
        throw std::invalid_argument("ContinuousDDIMSampler requires eta >= 0.");
    }

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    CompiledRuleGraph graph;
    if (opts.constraint_guidance) {
        graph = compile_rule_graph(rule_mask);
    }

    std::mt19937_64 rng(opts.seed);
    bool has_spare = false;
    float spare = 0.0f;

    std::array<float, 81 * 9> x0_clues{};
    std::array<float, 81 * 9> x_t{};
    std::array<float, 81 * 9> self_cond{};
    self_cond.fill(0.0f);

    for (int i = 0; i < 81; ++i) {
        const int d = puzzle[static_cast<std::size_t>(i)];
        float* c_row = x0_clues.data() + static_cast<std::size_t>(i) * 9;
        float* x_row = x_t.data() + static_cast<std::size_t>(i) * 9;
        if (d > 0) {
            for (int k = 0; k < 9; ++k) {
                c_row[k] = (k == d - 1) ? 1.0f : -1.0f;
                x_row[k] = c_row[k];
            }
        } else {
            for (int k = 0; k < 9; ++k) {
                c_row[k] = 0.0f;
                x_row[k] = box_muller_normal(rng, has_spare, spare);
            }
        }
    }

    ForwardWorkspace ws;
    std::array<float, 81 * kContinuousInputDim> model_in{};
    std::array<float, 81 * 9> x0_hat{};
    std::array<float, 81 * 9> x0_pred{};
    std::array<float, 81 * 9> scaled_logits{};
    std::array<float, 81 * 9> probs{};
    Grid prev_digits = puzzle;
    Grid cur_digits = puzzle;

    SampleResult res;
    if (opts.record_trajectory) {
        res.trajectory.reserve(static_cast<std::size_t>(opts.steps));
    }

    for (int step_idx = 0; step_idx < opts.steps; ++step_idx) {
        const auto step_t0 = Clock::now();
        const float t_cur = 1.0f - static_cast<float>(step_idx) / static_cast<float>(opts.steps);
        const float t_next = (step_idx == opts.steps - 1)
            ? 0.0f
            : 1.0f - static_cast<float>(step_idx + 1) / static_cast<float>(opts.steps);

        // Assemble [x_t (9), self_cond (9), clue_mask (1)]
        for (int i = 0; i < 81; ++i) {
            float* dst = model_in.data() + static_cast<std::size_t>(i) * kContinuousInputDim;
            const float* xt_row = x_t.data() + static_cast<std::size_t>(i) * 9;
            const float* sc_row = self_cond.data() + static_cast<std::size_t>(i) * 9;
            for (int k = 0; k < 9; ++k) dst[k] = xt_row[k];
            for (int k = 0; k < 9; ++k) dst[9 + k] = sc_row[k];
            dst[18] = (puzzle[static_cast<std::size_t>(i)] > 0) ? 1.0f : 0.0f;
        }

        model.forward_continuous(model_in.data(), t_cur, rule_mask, x0_hat.data(), ws, opts.gemm_mode);

        for (std::size_t idx = 0; idx < x0_hat.size(); ++idx) {
            x0_pred[idx] = std::clamp(x0_hat[idx], -1.0f, 1.0f);
        }
        self_cond = x0_pred;

        if (step_idx == opts.steps - 1) {
            for (int i = 0; i < 81; ++i) {
                const bool is_clue = puzzle[static_cast<std::size_t>(i)] > 0;
                const float* src = (is_clue ? x0_clues.data() : x0_pred.data()) + static_cast<std::size_t>(i) * 9;
                float* dst = x_t.data() + static_cast<std::size_t>(i) * 9;
                for (int k = 0; k < 9; ++k) dst[k] = src[k];
            }
        } else {
            const float ab_cur = cosine_alpha_bar(t_cur);
            const float ab_next = cosine_alpha_bar(t_next);
            const float sqrt_ab_cur = std::sqrt(ab_cur);
            const float sqrt_one_minus_ab_cur = std::sqrt(1.0f - ab_cur);
            const float sqrt_ab_next = std::sqrt(ab_next);

            float sigma = 0.0f;
            if (opts.eta > 0.0f) {
                const float term1 = std::max(0.0f, (1.0f - ab_next) / (1.0f - ab_cur));
                const float term2 = std::max(0.0f, 1.0f - ab_cur / ab_next);
                sigma = opts.eta * std::sqrt(term1) * std::sqrt(term2);
            }
            const float dir_coeff = std::sqrt(std::max(0.0f, 1.0f - ab_next - sigma * sigma));

            for (int i = 0; i < 81; ++i) {
                float* xt_row = x_t.data() + static_cast<std::size_t>(i) * 9;
                if (puzzle[static_cast<std::size_t>(i)] > 0) {
                    const float* c_row = x0_clues.data() + static_cast<std::size_t>(i) * 9;
                    for (int k = 0; k < 9; ++k) xt_row[k] = c_row[k];
                } else {
                    const float* p_row = x0_pred.data() + static_cast<std::size_t>(i) * 9;
                    for (int k = 0; k < 9; ++k) {
                        const float eps_hat = (xt_row[k] - sqrt_ab_cur * p_row[k]) / sqrt_one_minus_ab_cur;
                        float x_next = sqrt_ab_next * p_row[k] + dir_coeff * eps_hat;
                        if (sigma > 0.0f) {
                            x_next += sigma * box_muller_normal(rng, has_spare, spare);
                        }
                        xt_row[k] = x_next;
                    }
                }
            }
        }

        // Decode digits and probabilities (optional clue-peer constraint guidance on blank cells)
        for (int i = 0; i < 81; ++i) {
            const float* hr = x0_hat.data() + static_cast<std::size_t>(i) * 9;
            float* sr = scaled_logits.data() + static_cast<std::size_t>(i) * 9;
            std::uint16_t forbidden_mask = 0;
            if (opts.constraint_guidance && puzzle[static_cast<std::size_t>(i)] == 0) {
                for (int peer : graph.peers[static_cast<std::size_t>(i)]) {
                    const int pd = puzzle[static_cast<std::size_t>(peer)];
                    if (pd >= 1 && pd <= 9) {
                        forbidden_mask |= static_cast<std::uint16_t>(1u << (pd - 1));
                    }
                }
            }
            for (int d = 0; d < 9; ++d) {
                if (forbidden_mask != 0 && forbidden_mask != 0x1FFu && (forbidden_mask & (1u << d))) {
                    sr[d] = -std::numeric_limits<float>::infinity();
                } else {
                    sr[d] = hr[d] * kAuxCeScale;
                }
            }
        }

        std::vector<int> changed_cells;
        for (int i = 0; i < 81; ++i) {
            const int clue = puzzle[static_cast<std::size_t>(i)];
            if (clue > 0) {
                cur_digits[static_cast<std::size_t>(i)] = clue;
            } else {
                const float* sr = scaled_logits.data() + static_cast<std::size_t>(i) * 9;
                int best_d = 0;
                float best_v = sr[0];
                for (int d = 1; d < 9; ++d) {
                    if (sr[d] > best_v) {
                        best_v = sr[d];
                        best_d = d;
                    }
                }
                cur_digits[static_cast<std::size_t>(i)] = best_d + 1;
                if (opts.record_trajectory && cur_digits[static_cast<std::size_t>(i)] != prev_digits[static_cast<std::size_t>(i)]) {
                    changed_cells.push_back(i);
                }
            }
        }
        prev_digits = cur_digits;

        const double step_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - step_t0).count();

        if (opts.record_trajectory) {
            softmax_rows(scaled_logits.data(), probs.data(), 81, 9);
            TrajectoryStep ts;
            ts.step = step_idx + 1;
            ts.t = t_cur;
            ts.grid = grid_to_string(cur_digits);
            ts.newly_unmasked = std::move(changed_cells);
            fill_trajectory_probs(ts, probs.data(), puzzle);
            ts.conflicts_count = static_cast<int>(find_rule_conflicts(cur_digits, rule_mask).size());
            ts.step_ms = step_ms;
            res.trajectory.push_back(std::move(ts));
        }
    }

    res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    res.ms_per_step = res.total_ms / static_cast<double>(opts.steps);
    res.solution = cur_digits;
    res.conflicts = find_rule_conflicts(cur_digits, rule_mask);
    res.valid = is_valid_solution(cur_digits, rule_mask, &puzzle);
    return res;
}

}  // namespace sdif
