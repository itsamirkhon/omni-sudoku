"""Concrete data sources: HuggingFace `sapientinc/sudoku-extreme` and Rule-Aware Generator."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

from rules.registry import normalize_rule_ids, rule_ids_to_key
from rules.validator import is_valid_solution
from solver_generator.board import (
    DIFFICULTY_ORDER,
    canonical_solution_hash,
    normalize_grid_str,
)
from solver_generator.generator import generate_puzzle
from solver_generator.solver import solve_with_trace

HF_CLASSIC_DATASET_ID = "sapientinc/sudoku-extreme"


@dataclass(frozen=True)
class RawPuzzleItem:
    """Unsplit puzzle item produced by a data source before GroupSplit assignment."""

    puzzle: str
    solution: str
    rule_ids: tuple[str, ...]
    rule_key: str
    difficulty: str
    difficulty_score: float
    num_clues: int
    solution_canonical_hash: str
    solve_nodes: int
    solve_backtracks: int
    naked_singles: int
    hidden_singles: int
    solved_by_logic_only: bool
    source: str


def load_hf_sudoku_extreme(
    target_count: int,
    seed: int = 42,
    split_name: str = "train",
) -> list[RawPuzzleItem]:
    """Load Classic Sudoku puzzles from HuggingFace `sapientinc/sudoku-extreme`."""
    if target_count <= 0:
        return []

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` package is required for `--profile full` / HF classic loading. "
            "Install with: `uv sync --extra hf`."
        ) from exc

    ds = load_dataset(HF_CLASSIC_DATASET_ID, split=split_name)
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    items: list[RawPuzzleItem] = []
    seen_puzzles: set[str] = set()
    classic_rules = ("classic",)

    for idx in indices:
        if len(items) >= target_count:
            break
        row = ds[int(idx)]
        raw_puzzle = row.get("question") or row.get("puzzle") or row.get("quizzes")
        raw_solution = row.get("answer") or row.get("solution") or row.get("solutions")
        if not isinstance(raw_puzzle, str) or not isinstance(raw_solution, str):
            continue

        try:
            puzzle = normalize_grid_str(raw_puzzle)
            solution = normalize_grid_str(raw_solution)
        except ValueError:
            continue

        if puzzle in seen_puzzles:
            continue
        if not is_valid_solution(solution, classic_rules, puzzle):
            continue

        trace = solve_with_trace(puzzle, classic_rules, count_limit=2, node_budget=1500)
        if not trace.solved or trace.solution != solution or trace.solution_count != 1:
            continue

        seen_puzzles.add(puzzle)
        items.append(
            RawPuzzleItem(
                puzzle=puzzle,
                solution=solution,
                rule_ids=classic_rules,
                rule_key="classic",
                difficulty=trace.difficulty,
                difficulty_score=trace.difficulty_score,
                num_clues=sum(1 for ch in puzzle if ch != "0"),
                solution_canonical_hash=canonical_solution_hash(solution),
                solve_nodes=trace.nodes,
                solve_backtracks=trace.backtracks,
                naked_singles=trace.naked_singles,
                hidden_singles=trace.hidden_singles,
                solved_by_logic_only=trace.solved_by_logic_only,
                source=f"hf:{HF_CLASSIC_DATASET_ID}",
            )
        )

    return items


def generate_rule_family_puzzles(
    rule_ids: Iterable[str] | str,
    count: int,
    seed: int = 42,
    source_name: str = "rule_aware_generator",
    max_attempts: int = 6,
) -> list[RawPuzzleItem]:
    """Generate `count` strictly unique puzzles for `rule_ids` balanced across difficulty tiers."""
    if count <= 0:
        return []

    norm_rules = normalize_rule_ids(rule_ids)
    rule_key = rule_ids_to_key(norm_rules)
    rng = random.Random(seed)

    # Round-robin across all 4 difficulty tiers for balanced representation
    target_schedule = [
        DIFFICULTY_ORDER[i % len(DIFFICULTY_ORDER)] for i in range(count)
    ]

    items: list[RawPuzzleItem] = []
    seen_puzzles: set[str] = set()
    seen_hashes: set[str] = set()

    for target_diff in target_schedule:
        generated = None
        for _ in range(4):
            cand = generate_puzzle(
                norm_rules,
                rng=rng,
                target_difficulty=target_diff,
                max_attempts=max_attempts,
            )
            if cand.puzzle in seen_puzzles or cand.solution_canonical_hash in seen_hashes:
                continue
            generated = cand
            break

        if generated is None:
            # Allow same hash only if puzzle itself is novel after retries
            cand = generate_puzzle(
                norm_rules,
                rng=rng,
                target_difficulty=target_diff,
                max_attempts=max_attempts,
            )
            if cand.puzzle in seen_puzzles:
                continue
            generated = cand

        seen_puzzles.add(generated.puzzle)
        seen_hashes.add(generated.solution_canonical_hash)
        items.append(
            RawPuzzleItem(
                puzzle=generated.puzzle,
                solution=generated.solution,
                rule_ids=generated.rule_ids,
                rule_key=rule_key,
                difficulty=generated.difficulty,
                difficulty_score=generated.difficulty_score,
                num_clues=generated.clue_count,
                solution_canonical_hash=generated.solution_canonical_hash,
                solve_nodes=generated.solve_nodes,
                solve_backtracks=generated.solve_backtracks,
                naked_singles=generated.naked_singles,
                hidden_singles=generated.hidden_singles,
                solved_by_logic_only=generated.solved_by_logic_only,
                source=source_name,
            )
        )

    return items
