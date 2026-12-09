#include "diffusion/rules.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace sdif {

namespace {

std::array<int, 81> build_cell_hyper_window() {
    std::array<int, 81> win{};
    win.fill(-1);
    const int starts[4][2] = {{1, 1}, {1, 5}, {5, 1}, {5, 5}};
    for (int w = 0; w < 4; ++w) {
        for (int dr = 0; dr < 3; ++dr) {
            for (int dc = 0; dc < 3; ++dc) {
                const int cell = (starts[w][0] + dr) * 9 + (starts[w][1] + dc);
                win[static_cast<std::size_t>(cell)] = w;
            }
        }
    }
    return win;
}

const std::array<int, 81>& cell_hyper_window() {
    static const std::array<int, 81> table = build_cell_hyper_window();
    return table;
}

std::string cell_label(int idx) {
    const int r = idx / 9;
    const int c = idx % 9;
    return "R" + std::to_string(r + 1) + "C" + std::to_string(c + 1);
}

std::string to_lower_trim(std::string_view sv) {
    std::size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) ++start;
    std::size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) --end;
    std::string out;
    out.reserve(end - start);
    for (std::size_t i = start; i < end; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i]))));
    }
    return out;
}

int rule_name_to_index(const std::string& lower_name) {
    for (int i = 0; i < 5; ++i) {
        if (lower_name == kRuleOrder[static_cast<std::size_t>(i)]) {
            return i;
        }
    }
    return -1;
}

struct SolverState {
    std::array<std::uint16_t, 81> cand{};
    Grid val{};
};

bool assign_and_propagate(
    SolverState& st,
    int start_cell,
    int start_digit,
    const CompiledRuleGraph& graph
) {
    int queue_cells[81];
    int queue_digits[81];
    int q_head = 0;
    int q_tail = 0;

    queue_cells[q_tail] = start_cell;
    queue_digits[q_tail] = start_digit;
    ++q_tail;

    while (q_head < q_tail) {
        const int cell = queue_cells[q_head];
        const int digit = queue_digits[q_head];
        ++q_head;

        const std::uint16_t bit = static_cast<std::uint16_t>(1u << (digit - 1));
        if ((st.cand[static_cast<std::size_t>(cell)] & bit) == 0) {
            return false;
        }
        if (st.val[static_cast<std::size_t>(cell)] == digit) {
            continue;
        }
        if (st.val[static_cast<std::size_t>(cell)] != 0) {
            return false;
        }

        st.val[static_cast<std::size_t>(cell)] = digit;
        st.cand[static_cast<std::size_t>(cell)] = bit;

        for (int peer : graph.peers[static_cast<std::size_t>(cell)]) {
            std::uint16_t& pc = st.cand[static_cast<std::size_t>(peer)];
            if (pc & bit) {
                pc = static_cast<std::uint16_t>(pc & ~bit);
                if (pc == 0) {
                    return false;
                }
                if (st.val[static_cast<std::size_t>(peer)] == 0 && std::popcount(pc) == 1) {
                    const int forced_digit = std::countr_zero(pc) + 1;
                    queue_cells[q_tail] = peer;
                    queue_digits[q_tail] = forced_digit;
                    ++q_tail;
                }
            }
        }
    }
    return true;
}

void backtrack_mrv(
    const SolverState& st,
    const CompiledRuleGraph& graph,
    int max_solutions,
    int max_nodes,
    int& nodes_visited,
    ExactSolveResult& result
) {
    if (result.solutions_count >= max_solutions) {
        return;
    }
    if (nodes_visited >= max_nodes) {
        result.hit_node_limit = true;
        return;
    }
    ++nodes_visited;

    int best_cell = -1;
    int best_count = 10;
    for (int i = 0; i < 81; ++i) {
        if (st.val[static_cast<std::size_t>(i)] == 0) {
            const int cnt = std::popcount(st.cand[static_cast<std::size_t>(i)]);
            if (cnt == 0) {
                return;
            }
            if (cnt < best_count) {
                best_count = cnt;
                best_cell = i;
                if (cnt == 2) break;
            }
        }
    }

    if (best_cell == -1) {
        if (result.solutions_count == 0) {
            result.first_solution = st.val;
        }
        ++result.solutions_count;
        return;
    }

    std::uint16_t mask = st.cand[static_cast<std::size_t>(best_cell)];
    while (mask != 0 && result.solutions_count < max_solutions && !result.hit_node_limit) {
        const int digit = std::countr_zero(mask) + 1;
        mask = static_cast<std::uint16_t>(mask & (mask - 1));
        SolverState next = st;
        if (assign_and_propagate(next, best_cell, digit, graph)) {
            backtrack_mrv(next, graph, max_solutions, max_nodes, nodes_visited, result);
        }
    }
}

}  // namespace

RuleMask parse_rule_names(const std::vector<std::string>& rule_names) {
    RuleMask mask{1, 0, 0, 0, 0};
    for (const auto& raw : rule_names) {
        const std::string name = to_lower_trim(raw);
        if (name.empty()) continue;
        const int idx = rule_name_to_index(name);
        if (idx < 0) {
            throw std::invalid_argument("Unknown Sudoku rule id: '" + raw + "'");
        }
        mask[static_cast<std::size_t>(idx)] = 1;
    }
    return mask;
}

RuleMask parse_rule_key(std::string_view rule_key) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= rule_key.size()) {
        std::size_t pos = rule_key.find_first_of("+, ", start);
        if (pos == std::string_view::npos) {
            pos = rule_key.size();
        }
        if (pos > start) {
            parts.emplace_back(rule_key.substr(start, pos - start));
        }
        start = pos + 1;
    }
    return parse_rule_names(parts);
}

std::vector<std::string> rule_mask_to_names(const RuleMask& mask) {
    std::vector<std::string> out;
    for (int i = 0; i < 5; ++i) {
        if (mask[static_cast<std::size_t>(i)] != 0) {
            out.emplace_back(kRuleOrder[static_cast<std::size_t>(i)]);
        }
    }
    return out;
}

Grid parse_grid_string(std::string_view s) {
    Grid grid{};
    int idx = 0;
    for (char ch : s) {
        if (std::isspace(static_cast<unsigned char>(ch))) continue;
        if (idx >= 81) {
            throw std::invalid_argument("Sudoku grid string has more than 81 cells.");
        }
        if (ch == '.') {
            grid[static_cast<std::size_t>(idx++)] = 0;
        } else if (ch >= '0' && ch <= '9') {
            grid[static_cast<std::size_t>(idx++)] = ch - '0';
        } else {
            throw std::invalid_argument(std::string("Invalid character in Sudoku grid: ") + ch);
        }
    }
    if (idx != 81) {
        throw std::invalid_argument(
            "Sudoku grid string must contain exactly 81 digits (got " + std::to_string(idx) + ")."
        );
    }
    return grid;
}

std::string grid_to_string(const Grid& grid) {
    std::string out(81, '0');
    for (int i = 0; i < 81; ++i) {
        const int v = grid[static_cast<std::size_t>(i)];
        out[static_cast<std::size_t>(i)] = static_cast<char>('0' + std::clamp(v, 0, 9));
    }
    return out;
}

const std::array<float, 9 * 81 * 81>& base_edge_masks() {
    static const std::array<float, 9 * 81 * 81> masks = []() {
        std::array<float, 9 * 81 * 81> arr{};
        arr.fill(0.0f);
        const auto& hyper_win = cell_hyper_window();
        auto set_edge = [&](int ch, int i, int j) {
            arr[static_cast<std::size_t>(ch) * 81 * 81 + static_cast<std::size_t>(i) * 81 + j] = 1.0f;
        };

        // Channel 0: self
        for (int i = 0; i < 81; ++i) {
            set_edge(0, i, i);
        }

        for (int i = 0; i < 81; ++i) {
            const int r1 = i / 9;
            const int c1 = i % 9;
            const int b1 = (r1 / 3) * 3 + (c1 / 3);
            for (int j = i + 1; j < 81; ++j) {
                const int r2 = j / 9;
                const int c2 = j % 9;
                const int b2 = (r2 / 3) * 3 + (c2 / 3);
                const int dr = std::abs(r1 - r2);
                const int dc = std::abs(c1 - c2);

                if (r1 == r2) { set_edge(1, i, j); set_edge(1, j, i); }
                if (c1 == c2) { set_edge(2, i, j); set_edge(2, j, i); }
                if (b1 == b2) { set_edge(3, i, j); set_edge(3, j, i); }
                if (r1 == c1 && r2 == c2) { set_edge(4, i, j); set_edge(4, j, i); }
                if (r1 + c1 == 8 && r2 + c2 == 8) { set_edge(5, i, j); set_edge(5, j, i); }
                if (hyper_win[static_cast<std::size_t>(i)] != -1 &&
                    hyper_win[static_cast<std::size_t>(i)] == hyper_win[static_cast<std::size_t>(j)]) {
                    set_edge(6, i, j); set_edge(6, j, i);
                }
                if (std::max(dr, dc) == 1) { set_edge(7, i, j); set_edge(7, j, i); }
                if ((dr == 1 && dc == 2) || (dr == 2 && dc == 1)) {
                    set_edge(8, i, j); set_edge(8, j, i);
                }
            }
        }
        return arr;
    }();
    return masks;
}

void build_edge_tensor(const RuleMask& rule_mask, float* out_9x81x81) {
    const auto& base = base_edge_masks();
    constexpr std::size_t kChannelSize = 81 * 81;
    for (int ch = 0; ch < 9; ++ch) {
        const bool active = rule_mask[static_cast<std::size_t>(kChannelToRuleBit[static_cast<std::size_t>(ch)])] != 0;
        float* dst = out_9x81x81 + static_cast<std::size_t>(ch) * kChannelSize;
        if (active) {
            const float* src = base.data() + static_cast<std::size_t>(ch) * kChannelSize;
            std::copy_n(src, kChannelSize, dst);
        } else {
            std::fill_n(dst, kChannelSize, 0.0f);
        }
    }
}

CompiledRuleGraph compile_rule_graph(const RuleMask& rule_mask) {
    CompiledRuleGraph g;
    g.rule_mask = rule_mask;
    g.rule_mask[0] = 1;  // Classic is always active for Sudoku peer graph.
    const auto& base = base_edge_masks();

    for (int i = 0; i < 81; ++i) {
        g.peer_adj[static_cast<std::size_t>(i)].fill(0);
    }

    for (int ch = 1; ch < 9; ++ch) {
        if (g.rule_mask[static_cast<std::size_t>(kChannelToRuleBit[static_cast<std::size_t>(ch)])] == 0) {
            continue;
        }
        const float* ch_base = base.data() + static_cast<std::size_t>(ch) * 81 * 81;
        for (int i = 0; i < 81; ++i) {
            for (int j = 0; j < 81; ++j) {
                if (i != j && ch_base[static_cast<std::size_t>(i) * 81 + j] > 0.5f) {
                    g.peer_adj[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = 1;
                }
            }
        }
    }

    for (int i = 0; i < 81; ++i) {
        auto& p = g.peers[static_cast<std::size_t>(i)];
        p.reserve(32);
        for (int j = 0; j < 81; ++j) {
            if (g.peer_adj[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] != 0) {
                p.push_back(j);
            }
        }
    }
    return g;
}

std::vector<RuleConflict> find_rule_conflicts(const Grid& grid, const RuleMask& rule_mask) {
    std::vector<RuleConflict> conflicts;
    const auto& hyper_win = cell_hyper_window();
    const bool has_diag = rule_mask[1] != 0;
    const bool has_king = rule_mask[2] != 0;
    const bool has_knight = rule_mask[3] != 0;
    const bool has_hyper = rule_mask[4] != 0;

    for (int i = 0; i < 81; ++i) {
        const int d = grid[static_cast<std::size_t>(i)];
        if (d <= 0 || d > 9) continue;
        const int r1 = i / 9;
        const int c1 = i % 9;
        const int b1 = (r1 / 3) * 3 + (c1 / 3);

        for (int j = i + 1; j < 81; ++j) {
            if (grid[static_cast<std::size_t>(j)] != d) continue;
            const int r2 = j / 9;
            const int c2 = j % 9;
            const int b2 = (r2 / 3) * 3 + (c2 / 3);
            const int dr = std::abs(r1 - r2);
            const int dc = std::abs(c1 - c2);
            const std::string li = cell_label(i);
            const std::string lj = cell_label(j);

            if (r1 == r2) {
                conflicts.push_back({
                    "classic", "same_row", {i, j}, d,
                    "Duplicate digit " + std::to_string(d) + " in row " + std::to_string(r1 + 1) +
                        " (" + li + ", " + lj + ")."
                });
            }
            if (c1 == c2) {
                conflicts.push_back({
                    "classic", "same_col", {i, j}, d,
                    "Duplicate digit " + std::to_string(d) + " in column " + std::to_string(c1 + 1) +
                        " (" + li + ", " + lj + ")."
                });
            }
            if (b1 == b2) {
                conflicts.push_back({
                    "classic", "same_box", {i, j}, d,
                    "Duplicate digit " + std::to_string(d) + " in box " + std::to_string(b1 + 1) +
                        " (" + li + ", " + lj + ")."
                });
            }
            if (has_diag) {
                if (r1 == c1 && r2 == c2) {
                    conflicts.push_back({
                        "diagonal", "main_diag", {i, j}, d,
                        "Duplicate digit " + std::to_string(d) + " on main diagonal (" + li + ", " + lj + ")."
                    });
                }
                if (r1 + c1 == 8 && r2 + c2 == 8) {
                    conflicts.push_back({
                        "diagonal", "anti_diag", {i, j}, d,
                        "Duplicate digit " + std::to_string(d) + " on anti-diagonal (" + li + ", " + lj + ")."
                    });
                }
            }
            if (has_hyper &&
                hyper_win[static_cast<std::size_t>(i)] != -1 &&
                hyper_win[static_cast<std::size_t>(i)] == hyper_win[static_cast<std::size_t>(j)]) {
                conflicts.push_back({
                    "hyper", "hyper_window", {i, j}, d,
                    "Duplicate digit " + std::to_string(d) + " in hyper window " +
                        std::to_string(hyper_win[static_cast<std::size_t>(i)] + 1) +
                        " (" + li + ", " + lj + ")."
                });
            }
            if (has_king && std::max(dr, dc) == 1) {
                conflicts.push_back({
                    "anti_king", "anti_king", {i, j}, d,
                    "Anti-King violation for digit " + std::to_string(d) + " (" + li + ", " + lj + ")."
                });
            }
            if (has_knight && ((dr == 1 && dc == 2) || (dr == 2 && dc == 1))) {
                conflicts.push_back({
                    "anti_knight", "anti_knight", {i, j}, d,
                    "Anti-Knight violation for digit " + std::to_string(d) + " (" + li + ", " + lj + ")."
                });
            }
        }
    }
    return conflicts;
}

bool check_clues_preserved(const Grid& puzzle, const Grid& solution) {
    for (int i = 0; i < 81; ++i) {
        const int p = puzzle[static_cast<std::size_t>(i)];
        if (p != 0 && solution[static_cast<std::size_t>(i)] != p) {
            return false;
        }
    }
    return true;
}

bool is_valid_solution(const Grid& grid, const RuleMask& rule_mask, const Grid* puzzle) {
    for (int i = 0; i < 81; ++i) {
        if (grid[static_cast<std::size_t>(i)] < 1 || grid[static_cast<std::size_t>(i)] > 9) {
            return false;
        }
    }
    if (puzzle && !check_clues_preserved(*puzzle, grid)) {
        return false;
    }
    return find_rule_conflicts(grid, rule_mask).empty();
}

ExactSolveResult solve_exact(
    const Grid& puzzle,
    const RuleMask& rule_mask,
    int max_solutions,
    int max_nodes
) {
    ExactSolveResult result;
    if (!find_rule_conflicts(puzzle, rule_mask).empty()) {
        result.valid_clues = false;
        result.solutions_count = 0;
        return result;
    }
    result.valid_clues = true;

    const CompiledRuleGraph graph = compile_rule_graph(rule_mask);
    SolverState st;
    st.cand.fill(0x1FFu);
    st.val.fill(0);

    for (int i = 0; i < 81; ++i) {
        const int d = puzzle[static_cast<std::size_t>(i)];
        if (d > 0) {
            if (!assign_and_propagate(st, i, d, graph)) {
                result.solutions_count = 0;
                return result;
            }
        }
    }

    int nodes_visited = 0;
    backtrack_mrv(st, graph, std::max(1, max_solutions), std::max(1, max_nodes), nodes_visited, result);
    return result;
}

}  // namespace sdif
