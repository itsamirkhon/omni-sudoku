#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace sdif {

inline constexpr std::array<const char*, 5> kRuleOrder = {
    "classic",
    "diagonal",
    "anti_king",
    "anti_knight",
    "hyper",
};

inline constexpr std::array<const char*, 9> kEdgeChannelNames = {
    "self",
    "same_row",
    "same_col",
    "same_box",
    "main_diag",
    "anti_diag",
    "hyper_window",
    "anti_king",
    "anti_knight",
};

// Maps each of the 9 edge channels to its gating bit in kRuleOrder.
inline constexpr std::array<int, 9> kChannelToRuleBit = {0, 0, 0, 0, 1, 1, 4, 2, 3};

using RuleMask = std::array<std::uint8_t, 5>;
using Grid = std::array<int, 81>;

struct RuleConflict {
    std::string rule_id;
    std::string channel;
    std::array<int, 2> cells{0, 0};
    int digit = 0;
    std::string description;
};

struct CompiledRuleGraph {
    RuleMask rule_mask{1, 0, 0, 0, 0};
    std::array<std::vector<int>, 81> peers;
    std::array<std::array<std::uint8_t, 81>, 81> peer_adj{};
};

struct ExactSolveResult {
    bool valid_clues = false;
    int solutions_count = 0;
    Grid first_solution{};
    bool hit_node_limit = false;
};

// Parse rule list or '+' / ',' delimited string into canonical RuleMask (always sets classic bit 0).
RuleMask parse_rule_names(const std::vector<std::string>& rule_names);
RuleMask parse_rule_key(std::string_view rule_key);
std::vector<std::string> rule_mask_to_names(const RuleMask& mask);

// Parse/format 81-char Sudoku strings ('.' treated as '0').
Grid parse_grid_string(std::string_view s);
std::string grid_to_string(const Grid& grid);

// Precomputed 9x81x81 base edge masks and gated builder for SudokuDiT.
const std::array<float, 9 * 81 * 81>& base_edge_masks();
void build_edge_tensor(const RuleMask& rule_mask, float* out_9x81x81);

// Compile peer graph for active rules.
CompiledRuleGraph compile_rule_graph(const RuleMask& rule_mask);

// Find all rule-tagged conflicts among non-zero cells.
std::vector<RuleConflict> find_rule_conflicts(const Grid& grid, const RuleMask& rule_mask);

// Check whether all non-zero clues in `puzzle` match `solution`.
bool check_clues_preserved(const Grid& puzzle, const Grid& solution);

// Return true iff grid has all 81 cells in 1..9, zero conflicts, and preserves clues (if provided).
bool is_valid_solution(const Grid& grid, const RuleMask& rule_mask, const Grid* puzzle = nullptr);

// Fast bitmask MRV + constraint-propagation exact solver.
ExactSolveResult solve_exact(
    const Grid& puzzle,
    const RuleMask& rule_mask,
    int max_solutions = 2,
    int max_nodes = 500000
);

}  // namespace sdif
