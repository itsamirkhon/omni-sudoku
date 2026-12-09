"""Fast bitmask + Naked/Hidden Singles + MRV backtracking solver for multi-variant Sudoku."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from rules.registry import CompiledRules, compile_rule_graph

from solver_generator.board import normalize_grid_str

_ALL_MASK = 0x1FF
_DIGIT_TO_BIT = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
_BIT_TO_DIGIT = {1 << (d - 1): d for d in range(1, 10)}


@dataclass(frozen=True)
class SolveResult:
    """Detailed solver trace and difficulty classification."""

    solved: bool
    solution: str | None
    solution_count: int
    is_unique: bool
    nodes: int
    backtracks: int
    max_depth: int
    naked_singles: int
    hidden_singles: int
    solved_by_logic_only: bool
    difficulty: str
    difficulty_score: float
    node_limit_hit: bool = False


def _assign_and_propagate(
    val: list[int],
    cand: list[int],
    peers: tuple[tuple[int, ...], ...],
    houses: tuple[tuple[int, ...], ...],
    queue: list[tuple[int, int]],
    count_initial: bool = False,
) -> tuple[bool, int, int]:
    """Propagate naked singles and hidden singles to a fixed point.

    Returns (ok, naked_singles_found, hidden_singles_found).
    """
    naked_count = 0
    hidden_count = 0
    bit_to_digit = _BIT_TO_DIGIT
    all_mask = _ALL_MASK

    while True:
        while queue:
            cell, bit = queue.pop()
            existing = val[cell]
            if existing:
                if cand[cell] != bit:
                    return False, naked_count, hidden_count
                continue
            if not (cand[cell] & bit):
                return False, naked_count, hidden_count

            val[cell] = bit_to_digit[bit]
            cand[cell] = bit
            if count_initial:
                naked_count += 1

            for p in peers[cell]:
                mp = cand[p]
                if mp & bit:
                    new_m = mp ^ bit
                    if new_m == 0:
                        return False, naked_count, hidden_count
                    cand[p] = new_m
                    if val[p] == 0 and (new_m & (new_m - 1)) == 0:
                        queue.append((p, new_m))

        count_initial = True

        # Hidden singles pass over all active houses
        found_hidden = False
        for house in houses:
            once = 0
            twice = 0
            assigned = 0
            for c in house:
                if val[c]:
                    assigned |= cand[c]
                else:
                    mc = cand[c]
                    twice |= once & mc
                    once |= mc

            if (assigned | once) != all_mask:
                return False, naked_count, hidden_count

            unique = once & ~twice & ~assigned
            if unique:
                while unique:
                    bit = unique & -unique
                    unique ^= bit
                    for c in house:
                        if val[c] == 0 and (cand[c] & bit):
                            queue.append((c, bit))
                            hidden_count += 1
                            found_hidden = True
                            break
                if found_hidden:
                    break

        if not found_hidden:
            return True, naked_count, hidden_count


def _init_state(
    cleaned: str,
    compiled: CompiledRules,
) -> tuple[bool, list[int], list[int], int, int]:
    """Initialize solver arrays from an 81-char grid string and run initial logic propagation."""
    val = [0] * 81
    cand = [_ALL_MASK] * 81
    initial_queue: list[tuple[int, int]] = []

    for idx, ch in enumerate(cleaned):
        d = ord(ch) - 48
        if d:
            initial_queue.append((idx, _DIGIT_TO_BIT[d]))

    ok, naked, hidden = _assign_and_propagate(
        val,
        cand,
        compiled.peers,
        compiled.houses,
        initial_queue,
        count_initial=False,
    )
    # Note: initial clues themselves were popped with count_initial=False, while any cascading
    # naked singles generated inside the first loop were not yet counted; adjust precisely by
    # computing total logic fills minus initial clues and hidden singles.
    if ok:
        initial_clues = sum(1 for ch in cleaned if ch != "0")
        total_filled = sum(1 for v in val if v != 0)
        naked = max(0, total_filled - initial_clues - hidden)
    return ok, val, cand, naked, hidden


def classify_difficulty(
    clue_count: int,
    nodes: int,
    backtracks: int,
    max_depth: int,
    naked_singles: int,
    hidden_singles: int,
    solved_by_logic_only: bool,
) -> tuple[str, float]:
    """Classify puzzle difficulty into ('easy', 'medium', 'hard', 'extreme') with numeric score."""
    blanks = 81 - clue_count
    score = round(
        0.25 * blanks
        + 0.12 * naked_singles
        + 0.90 * hidden_singles
        + 3.50 * backtracks
        + 1.60 * nodes
        + 5.50 * max_depth,
        3,
    )

    if solved_by_logic_only:
        if hidden_singles <= 5 and clue_count >= 28:
            return "easy", score
        return "medium", score

    if backtracks <= 1 and max_depth <= 1 and nodes <= 4:
        return "medium", score
    if backtracks <= 12 and nodes <= 30 and max_depth <= 3:
        return "hard", score
    return "extreme", score


def solve_logic_only(
    puzzle: str,
    rule_ids: Iterable[str] | str,
) -> tuple[bool, str]:
    """Apply only Naked + Hidden Singles propagation without any guessing/backtracking.

    Returns (solved, 81-char grid string with '0' for any unresolved blanks).
    """
    cleaned = normalize_grid_str(puzzle)
    compiled = compile_rule_graph(rule_ids)
    ok, val, _, _, _ = _init_state(cleaned, compiled)
    if not ok:
        return False, cleaned
    solved = all(v != 0 for v in val)
    return solved, "".join(str(v) for v in val)


def solve_with_trace(
    puzzle: str,
    rule_ids: Iterable[str] | str,
    count_limit: int = 2,
    node_budget: int | None = None,
) -> SolveResult:
    """Solve a rule-conditioned Sudoku with MRV backtracking and full trace statistics."""
    if count_limit < 1:
        raise ValueError("count_limit must be >= 1.")

    cleaned = normalize_grid_str(puzzle)
    compiled = compile_rule_graph(rule_ids)
    clue_count = sum(1 for ch in cleaned if ch != "0")

    ok, val, cand, init_naked, init_hidden = _init_state(cleaned, compiled)
    if not ok:
        return SolveResult(
            solved=False,
            solution=None,
            solution_count=0,
            is_unique=False,
            nodes=0,
            backtracks=0,
            max_depth=0,
            naked_singles=0,
            hidden_singles=0,
            solved_by_logic_only=False,
            difficulty="extreme",
            difficulty_score=0.0,
            node_limit_hit=False,
        )

    if all(v != 0 for v in val):
        sol_str = "".join(str(v) for v in val)
        diff, score = classify_difficulty(
            clue_count=clue_count,
            nodes=0,
            backtracks=0,
            max_depth=0,
            naked_singles=init_naked,
            hidden_singles=init_hidden,
            solved_by_logic_only=True,
        )
        return SolveResult(
            solved=True,
            solution=sol_str,
            solution_count=1,
            is_unique=True,
            nodes=0,
            backtracks=0,
            max_depth=0,
            naked_singles=init_naked,
            hidden_singles=init_hidden,
            solved_by_logic_only=True,
            difficulty=diff,
            difficulty_score=score,
            node_limit_hit=False,
        )

    peers = compiled.peers
    houses = compiled.houses
    solutions: list[str] = []
    nodes = 0
    backtracks = 0
    max_depth = 0
    total_naked = init_naked
    total_hidden = init_hidden
    node_limit_hit = False

    def dfs(cur_val: list[int], cur_cand: list[int], depth: int) -> None:
        nonlocal nodes, backtracks, max_depth, total_naked, total_hidden, node_limit_hit

        if len(solutions) >= count_limit:
            return
        if node_budget is not None and nodes >= node_budget:
            node_limit_hit = True
            return

        # Pick MRV cell
        best_cell = -1
        best_count = 10
        for idx in range(81):
            if cur_val[idx] == 0:
                cnt = cur_cand[idx].bit_count()
                if cnt == 0:
                    backtracks += 1
                    return
                if cnt < best_count:
                    best_count = cnt
                    best_cell = idx
                    if cnt == 2:
                        break

        if best_cell == -1:
            solutions.append("".join(str(v) for v in cur_val))
            return

        if depth + 1 > max_depth:
            max_depth = depth + 1

        mask = cur_cand[best_cell]
        while mask:
            if len(solutions) >= count_limit:
                return
            if node_budget is not None and nodes >= node_budget:
                node_limit_hit = True
                return

            bit = mask & -mask
            mask ^= bit
            nodes += 1

            next_val = cur_val[:]
            next_cand = cur_cand[:]
            prop_ok, n_naked, n_hidden = _assign_and_propagate(
                next_val,
                next_cand,
                peers,
                houses,
                [(best_cell, bit)],
                count_initial=False,
            )
            if not prop_ok:
                backtracks += 1
                continue

            total_naked += n_naked
            total_hidden += n_hidden
            dfs(next_val, next_cand, depth + 1)

    dfs(val, cand, 0)

    sol_count = len(solutions)
    solved = sol_count >= 1
    first_sol = solutions[0] if solved else None
    diff, score = classify_difficulty(
        clue_count=clue_count,
        nodes=nodes,
        backtracks=backtracks,
        max_depth=max_depth,
        naked_singles=total_naked,
        hidden_singles=total_hidden,
        solved_by_logic_only=False,
    )

    return SolveResult(
        solved=solved,
        solution=first_sol,
        solution_count=sol_count,
        is_unique=(sol_count == 1 and not node_limit_hit),
        nodes=nodes,
        backtracks=backtracks,
        max_depth=max_depth,
        naked_singles=total_naked,
        hidden_singles=total_hidden,
        solved_by_logic_only=False,
        difficulty=diff,
        difficulty_score=score,
        node_limit_hit=node_limit_hit,
    )


def count_solutions(
    puzzle: str,
    rule_ids: Iterable[str] | str,
    limit: int = 2,
    node_budget: int | None = None,
) -> int:
    """Count solutions to `puzzle` under `rule_ids` up to `limit`."""
    res = solve_with_trace(puzzle, rule_ids, count_limit=limit, node_budget=node_budget)
    return res.solution_count
