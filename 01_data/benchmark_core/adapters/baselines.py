"""Built-in rule-aware Sudoku baseline adapters."""

from __future__ import annotations

import random
import time

from solver_generator.board import compute_candidates
from solver_generator.solver import solve_logic_only, solve_with_trace

from benchmark_core.protocol import BenchmarkTask, Prediction, SudokuModelAdapter


class ExactBacktrackingAdapter(SudokuModelAdapter):
    """Exact bitmask + singles + MRV backtracking solver (100% ceiling baseline)."""

    adapter_type = "exact_backtracking"

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or "Exact Backtracking (Rule-Aware)"

    def solve_one(self, task: BenchmarkTask) -> Prediction:
        t0 = time.perf_counter()
        result = solve_with_trace(task.puzzle, task.rule_ids, count_limit=1)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        solution = getattr(result, "solution", None)
        solved = bool(solution) and len(solution) == 81 and "0" not in solution
        return Prediction(
            puzzle_id=task.puzzle_id,
            predicted_grid=solution if solved else None,
            latency_ms=latency_ms,
            parse_ok=solved,
            raw_output=solution,
            error=None if solved else "No solution found by exact solver",
        )


class LogicOnlyAdapter(SudokuModelAdapter):
    """Pure Naked + Hidden Singles propagation without search/backtracking."""

    adapter_type = "logic_only"

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or "Logic-Only (Singles Propagation)"

    def solve_one(self, task: BenchmarkTask) -> Prediction:
        t0 = time.perf_counter()
        solved, grid = solve_logic_only(task.puzzle, task.rule_ids)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        valid_len = isinstance(grid, str) and len(grid) == 81
        return Prediction(
            puzzle_id=task.puzzle_id,
            predicted_grid=grid if valid_len else None,
            latency_ms=latency_ms,
            parse_ok=valid_len,
            raw_output=grid,
            error=None if solved else "Stuck after logic-only singles propagation",
        )


class RandomLegalAdapter(SudokuModelAdapter):
    """Fills each blank with a random initially legal candidate under active rules."""

    adapter_type = "random_legal"

    def __init__(self, seed: int = 42, model_name: str | None = None) -> None:
        self.seed = int(seed)
        self.model_name = model_name or f"Random Legal Candidates (seed={self.seed})"

    def solve_one(self, task: BenchmarkTask) -> Prediction:
        t0 = time.perf_counter()
        rng = random.Random(f"{self.seed}:{task.puzzle_id}")
        candidates = compute_candidates(task.puzzle, task.rule_ids)
        chars = list(task.puzzle.replace(".", "0"))

        for idx, ch in enumerate(chars):
            if ch == "0":
                cell_cands = list(candidates[idx]) if idx < len(candidates) else []
                if cell_cands:
                    chars[idx] = str(rng.choice(cell_cands))
                else:
                    chars[idx] = str(rng.randint(1, 9))

        predicted = "".join(chars)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return Prediction(
            puzzle_id=task.puzzle_id,
            predicted_grid=predicted,
            latency_ms=latency_ms,
            parse_ok=True,
            raw_output=predicted,
        )
