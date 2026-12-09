#pragma once

#include "diffusion/rules.hpp"
#include "model/sudoku_dit.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace sdif {

enum class UnmaskStrategy {
    Margin,
    Confidence,
    Entropy,
    Random,
};

UnmaskStrategy parse_unmask_strategy(const std::string& name);
const char* unmask_strategy_name(UnmaskStrategy s) noexcept;

struct TrajectoryStep {
    int step = 0;
    float t = 0.0f;
    std::string grid;
    std::vector<int> newly_unmasked;
    std::array<float, 81> confidence{};
    std::array<float, 81> entropy{};
    std::array<std::array<float, 9>, 81> probs{};
    int conflicts_count = 0;
    double step_ms = 0.0;
};

struct SampleResult {
    Grid solution{};
    bool valid = false;
    std::vector<RuleConflict> conflicts;
    double total_ms = 0.0;
    double ms_per_step = 0.0;
    std::vector<TrajectoryStep> trajectory;
};

struct MaskedSampleOptions {
    int steps = 32;
    UnmaskStrategy strategy = UnmaskStrategy::Margin;
    float temperature = 0.0f;
    bool constraint_guidance = false;
    std::uint64_t seed = 42;
    bool record_trajectory = false;
    GemmMode gemm_mode = GemmMode::Optimized;
};

struct ContinuousSampleOptions {
    int steps = 32;
    float eta = 0.0f;
    bool constraint_guidance = false;
    std::uint64_t seed = 42;
    bool record_trajectory = false;
    GemmMode gemm_mode = GemmMode::Optimized;
};

float cosine_alpha_bar(float t, float s = 0.008f) noexcept;

class MaskedDiffusionSampler {
public:
    static SampleResult sample(
        const SudokuDiT& model,
        const Grid& puzzle,
        const RuleMask& rule_mask,
        const MaskedSampleOptions& opts = {}
    );
};

class ContinuousDDIMSampler {
public:
    static SampleResult sample(
        const SudokuDiT& model,
        const Grid& puzzle,
        const RuleMask& rule_mask,
        const ContinuousSampleOptions& opts = {}
    );
};

}  // namespace sdif
