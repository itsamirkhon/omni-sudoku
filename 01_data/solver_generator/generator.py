"""Rule-aware unique Sudoku puzzle generator with node-budget restarts."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

from rules.registry import CompiledRules, compile_rule_graph

from solver_generator.board import (
    DIFFICULTY_ORDER,
    DIFFICULTY_TO_ID,
    canonical_solution_hash,
)
from solver_generator.solver import (
    _ALL_MASK,
    _assign_and_propagate,
    solve_with_trace,
)

# Bounded search budget per uniqueness check during carving so adversarial
# low-clue subtrees (especially in anti-knight / OOD combos) never stall.
_CARVE_NODE_BUDGET = 350


@dataclass(frozen=True)
class GeneratedPuzzle:
    """A freshly generated, strictly unique rule-conditioned Sudoku puzzle."""

    puzzle: str
    solution: str
    rule_ids: tuple[str, ...]
    rule_key: str
    difficulty: str
    difficulty_score: float
    clue_count: int
    solution_canonical_hash: str
    solve_nodes: int
    solve_backtracks: int
    naked_singles: int
    hidden_singles: int
    solved_by_logic_only: bool


def _generate_complete_grid_once(
    compiled: CompiledRules,
    rng: random.Random,
    node_budget: int,
) -> str | None:
    peers = compiled.peers
    houses = compiled.houses
    nodes = 0
    found: str | None = None

    def dfs(cur_val: list[int], cur_cand: list[int]) -> bool:
        nonlocal nodes, found
        if nodes >= node_budget:
            return False

        best_cell = -1
        best_count = 10
        tied: list[int] = []
        for idx in range(81):
            if cur_val[idx] == 0:
                cnt = cur_cand[idx].bit_count()
                if cnt == 0:
                    return False
                if cnt < best_count:
                    best_count = cnt
                    best_cell = idx
                    tied = [idx]
                elif cnt == best_count:
                    tied.append(idx)

        if best_cell == -1:
            found = "".join(str(v) for v in cur_val)
            return True

        chosen_cell = rng.choice(tied)
        mask = cur_cand[chosen_cell]
        bits: list[int] = []
        while mask:
            bit = mask & -mask
            mask ^= bit
            bits.append(bit)
        rng.shuffle(bits)

        for bit in bits:
            if nodes >= node_budget:
                return False
            nodes += 1
            next_val = cur_val[:]
            next_cand = cur_cand[:]
            ok, _, _ = _assign_and_propagate(
                next_val,
                next_cand,
                peers,
                houses,
                [(chosen_cell, bit)],
                count_initial=False,
            )
            if ok and dfs(next_val, next_cand):
                return True
        return False

    val = [0] * 81
    cand = [_ALL_MASK] * 81
    if dfs(val, cand) and found is not None:
        return found
    return None


def generate_complete_grid(
    rule_ids: Iterable[str] | str,
    rng: random.Random | None = None,
    node_budget: int = 350,
    max_restarts: int = 150,
) -> str:
    """Generate a valid completed 9x9 grid satisfying `rule_ids` via node-budget restarts."""
    if rng is None:
        rng = random.Random()
    compiled = compile_rule_graph(rule_ids)

    budget = node_budget
    for attempt in range(max_restarts):
        grid = _generate_complete_grid_once(compiled, rng, node_budget=budget)
        if grid is not None:
            return grid
        if attempt > 0 and attempt % 25 == 0:
            budget = int(budget * 1.5)

    raise RuntimeError(
        f"Failed to generate complete grid for rules {compiled.rule_key!r} "
        f"after {max_restarts} restarts."
    )


def _carve_puzzle(
    solution: str,
    rule_ids: tuple[str, ...],
    rng: random.Random,
    target_difficulty: str | None,
) -> str:
    """Carve clues from `solution` while preserving strict uniqueness within bounded search."""
    grid = list(solution)
    clues = 81
    order = list(range(81))
    rng.shuffle(order)

    # Phase 1: Fast batch removal while board is still heavily clued (>= 42 clues).
    # For constrained variants, 45 clues are almost always trivially unique by logic alone.
    idx = 0
    fast_floor = 44 if target_difficulty == "easy" else 38
    while idx < 81 and clues > fast_floor:
        batch_size = min(4, 81 - idx, clues - fast_floor)
        batch = order[idx : idx + batch_size]
        saved = [(pos, grid[pos]) for pos in batch]
        for pos in batch:
            grid[pos] = "0"

        trace = solve_with_trace(
            "".join(grid),
            rule_ids,
            count_limit=2,
            node_budget=_CARVE_NODE_BUDGET,
        )
        if trace.is_unique and (
            target_difficulty != "easy" or trace.solved_by_logic_only
        ):
            clues -= batch_size
            idx += batch_size
        else:
            for pos, ch in saved:
                grid[pos] = ch
            break

    # Phase 2: Fine-grained 1-by-1 carving with difficulty-aware early stop.
    if target_difficulty == "easy":
        clue_floor = rng.randint(31, 38)
    elif target_difficulty == "medium":
        clue_floor = rng.randint(23, 31)
    else:
        clue_floor = 0

    best_target_puzzle: str | None = None

    for pos in order[idx:]:
        if clues <= clue_floor:
            break
        saved_ch = grid[pos]
        grid[pos] = "0"
        candidate_str = "".join(grid)

        trace = solve_with_trace(
            candidate_str,
            rule_ids,
            count_limit=2,
            node_budget=_CARVE_NODE_BUDGET,
        )
        if not trace.is_unique:
            grid[pos] = saved_ch
            continue

        clues -= 1

        if target_difficulty == "easy":
            if trace.difficulty == "easy":
                best_target_puzzle = candidate_str
                if clues <= clue_floor + 2:
                    break
            else:
                # Overshot easy into medium/hard; undo this removal and stop.
                grid[pos] = saved_ch
                clues += 1
                if best_target_puzzle is not None:
                    return best_target_puzzle
                break
        elif target_difficulty == "medium":
            if trace.difficulty == "medium":
                best_target_puzzle = candidate_str
                if clues <= rng.randint(25, 31):
                    break
            elif DIFFICULTY_TO_ID[trace.difficulty] > DIFFICULTY_TO_ID["medium"]:
                grid[pos] = saved_ch
                clues += 1
                if best_target_puzzle is not None:
                    return best_target_puzzle
        elif target_difficulty == "hard":
            if trace.difficulty == "hard":
                best_target_puzzle = candidate_str
                # Stop once solidly in hard rather than overshooting to extreme
                if trace.backtracks >= 2 or trace.nodes >= 8:
                    return candidate_str
            elif trace.difficulty == "extreme":
                grid[pos] = saved_ch
                clues += 1
                if best_target_puzzle is not None:
                    return best_target_puzzle
        elif target_difficulty == "extreme" and trace.difficulty == "extreme":
            return candidate_str

    return best_target_puzzle if best_target_puzzle is not None else "".join(grid)


def generate_puzzle(
    rule_ids: Iterable[str] | str,
    rng: random.Random | None = None,
    target_difficulty: str | None = None,
    max_attempts: int = 8,
) -> GeneratedPuzzle:
    """Generate a strictly unique puzzle for `rule_ids`, optionally targeting a difficulty tier."""
    if rng is None:
        rng = random.Random()
    if target_difficulty is not None and target_difficulty not in DIFFICULTY_ORDER:
        raise ValueError(
            f"Unknown target_difficulty {target_difficulty!r}. Expected one of {DIFFICULTY_ORDER}."
        )
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")

    compiled = compile_rule_graph(rule_ids)
    norm_rules = compiled.rule_ids
    target_id = DIFFICULTY_TO_ID[target_difficulty] if target_difficulty is not None else None

    best_result: GeneratedPuzzle | None = None
    best_rank: tuple[int, float] | None = None

    for _ in range(max_attempts):
        solution = generate_complete_grid(norm_rules, rng=rng)
        puzzle = _carve_puzzle(solution, norm_rules, rng=rng, target_difficulty=target_difficulty)
        trace = solve_with_trace(
            puzzle,
            norm_rules,
            count_limit=2,
            node_budget=_CARVE_NODE_BUDGET * 2,
        )

        if not trace.solved or not trace.is_unique or trace.solution != solution:
            continue

        clue_count = sum(1 for ch in puzzle if ch != "0")
        candidate = GeneratedPuzzle(
            puzzle=puzzle,
            solution=solution,
            rule_ids=norm_rules,
            rule_key=compiled.rule_key,
            difficulty=trace.difficulty,
            difficulty_score=trace.difficulty_score,
            clue_count=clue_count,
            solution_canonical_hash=canonical_solution_hash(solution),
            solve_nodes=trace.nodes,
            solve_backtracks=trace.backtracks,
            naked_singles=trace.naked_singles,
            hidden_singles=trace.hidden_singles,
            solved_by_logic_only=trace.solved_by_logic_only,
        )

        if target_difficulty is None or candidate.difficulty == target_difficulty:
            return candidate

        assert target_id is not None
        diff_dist = abs(DIFFICULTY_TO_ID[candidate.difficulty] - target_id)
        tie_breaker = (
            -candidate.difficulty_score
            if target_difficulty in ("hard", "extreme")
            else candidate.difficulty_score
        )
        rank = (diff_dist, tie_breaker)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_result = candidate

    if best_result is None:
        raise RuntimeError(f"Failed to generate a unique puzzle for rules {compiled.rule_key!r}.")
    return best_result
