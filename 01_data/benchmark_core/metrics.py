"""Rule-aware prediction evaluation and metric aggregation."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from rules.validator import check_clues_preserved, find_rule_conflicts
from solver_generator.board import DIFFICULTY_ORDER

from benchmark_core.protocol import BenchmarkTask, Prediction


@dataclass(slots=True)
class EvaluatedItem:
    """Evaluation outcome for a single puzzle prediction."""

    puzzle_id: str
    difficulty: str
    rule_key: str
    rule_ids: tuple[str, ...]
    is_ood_rules: bool
    predicted_grid: str | None
    parse_ok: bool
    exact_match: bool
    clues_preserved: bool
    clue_violation_indices: list[int]
    constraint_valid: bool
    blank_cells: int
    correct_blank_cells: int
    cell_accuracy: float
    conflict_count: int
    conflicts: list[dict[str, Any]]
    latency_ms: float
    raw_output: str | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "puzzle_id": self.puzzle_id,
            "difficulty": self.difficulty,
            "rule_key": self.rule_key,
            "rule_ids": list(self.rule_ids),
            "is_ood_rules": self.is_ood_rules,
            "predicted_grid": self.predicted_grid,
            "parse_ok": self.parse_ok,
            "exact_match": self.exact_match,
            "clues_preserved": self.clues_preserved,
            "clue_violation_indices": list(self.clue_violation_indices),
            "constraint_valid": self.constraint_valid,
            "blank_cells": self.blank_cells,
            "correct_blank_cells": self.correct_blank_cells,
            "cell_accuracy": self.cell_accuracy,
            "conflict_count": self.conflict_count,
            "conflicts": self.conflicts,
            "latency_ms": self.latency_ms,
            "raw_output": self.raw_output,
            "error": self.error,
        }


def _is_valid_grid_str(grid: str | None) -> bool:
    return isinstance(grid, str) and len(grid) == 81 and all("0" <= ch <= "9" for ch in grid)


def evaluate_prediction(task: BenchmarkTask, pred: Prediction) -> EvaluatedItem:
    """Evaluate one model prediction against ground-truth solution and active Sudoku rules."""
    blank_cells = sum(1 for ch in task.puzzle if ch in ("0", "."))
    predicted = (
        pred.predicted_grid.replace(".", "0")
        if isinstance(pred.predicted_grid, str)
        else None
    )
    parse_ok = bool(pred.parse_ok) and _is_valid_grid_str(predicted)

    if not parse_ok or predicted is None:
        return EvaluatedItem(
            puzzle_id=task.puzzle_id,
            difficulty=task.difficulty,
            rule_key=task.rule_key,
            rule_ids=task.rule_ids,
            is_ood_rules=task.is_ood_rules,
            predicted_grid=None,
            parse_ok=False,
            exact_match=False,
            clues_preserved=False,
            clue_violation_indices=[],
            constraint_valid=False,
            blank_cells=blank_cells,
            correct_blank_cells=0,
            cell_accuracy=0.0,
            conflict_count=0,
            conflicts=[],
            latency_ms=float(pred.latency_ms),
            raw_output=pred.raw_output,
            error=pred.error,
            extra=dict(pred.extra),
        )

    clues_preserved, clue_violations = check_clues_preserved(task.puzzle, predicted)
    raw_conflicts = find_rule_conflicts(predicted, task.rule_ids)
    conflicts = [c.to_dict() for c in raw_conflicts]
    has_unfilled = "0" in predicted
    constraint_valid = bool(clues_preserved and not has_unfilled and len(conflicts) == 0)
    exact_match = predicted == task.solution

    correct_blanks = 0
    for p_ch, s_ch, pred_ch in zip(task.puzzle, task.solution, predicted, strict=True):
        if p_ch in ("0", ".") and pred_ch == s_ch:
            correct_blanks += 1

    cell_accuracy = (
        correct_blanks / blank_cells if blank_cells > 0 else (1.0 if exact_match else 0.0)
    )

    return EvaluatedItem(
        puzzle_id=task.puzzle_id,
        difficulty=task.difficulty,
        rule_key=task.rule_key,
        rule_ids=task.rule_ids,
        is_ood_rules=task.is_ood_rules,
        predicted_grid=predicted,
        parse_ok=True,
        exact_match=exact_match,
        clues_preserved=bool(clues_preserved),
        clue_violation_indices=list(clue_violations),
        constraint_valid=constraint_valid,
        blank_cells=blank_cells,
        correct_blank_cells=correct_blanks,
        cell_accuracy=cell_accuracy,
        conflict_count=len(conflicts),
        conflicts=conflicts,
        latency_ms=float(pred.latency_ms),
        raw_output=pred.raw_output,
        error=pred.error,
        extra=dict(pred.extra),
    )


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_values[lo])
    frac = rank - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _summarize_group(items: Sequence[EvaluatedItem]) -> dict[str, Any]:
    count = len(items)
    if count == 0:
        return {
            "count": 0,
            "solved_count": 0,
            "exact_board_solve_rate": 0.0,
            "cell_accuracy": 0.0,
            "clue_preservation_rate": 0.0,
            "constraint_validity_rate": 0.0,
            "parse_success_rate": 0.0,
            "avg_conflicts": 0.0,
            "latency_ms_mean": 0.0,
            "latency_ms_p50": 0.0,
            "latency_ms_p95": 0.0,
        }

    solved_count = sum(1 for item in items if item.exact_match)
    total_blanks = sum(item.blank_cells for item in items)
    total_correct_blanks = sum(item.correct_blank_cells for item in items)
    cell_acc = (
        total_correct_blanks / total_blanks
        if total_blanks > 0
        else sum(item.cell_accuracy for item in items) / count
    )

    latencies = sorted(float(item.latency_ms) for item in items)
    return {
        "count": count,
        "solved_count": solved_count,
        "exact_board_solve_rate": round(solved_count / count, 6),
        "cell_accuracy": round(cell_acc, 6),
        "clue_preservation_rate": round(
            sum(1 for item in items if item.clues_preserved) / count, 6
        ),
        "constraint_validity_rate": round(
            sum(1 for item in items if item.constraint_valid) / count, 6
        ),
        "parse_success_rate": round(sum(1 for item in items if item.parse_ok) / count, 6),
        "avg_conflicts": round(sum(item.conflict_count for item in items) / count, 6),
        "latency_ms_mean": round(sum(latencies) / count, 3),
        "latency_ms_p50": round(_percentile(latencies, 50.0), 3),
        "latency_ms_p95": round(_percentile(latencies, 95.0), 3),
    }


def aggregate_metrics(items: Sequence[EvaluatedItem]) -> dict[str, Any]:
    """Aggregate benchmark metrics overall, by difficulty, by rule, ID vs OOD, and conflicts."""
    by_diff_groups: dict[str, list[EvaluatedItem]] = defaultdict(list)
    by_rule_groups: dict[str, list[EvaluatedItem]] = defaultdict(list)
    in_dist: list[EvaluatedItem] = []
    ood: list[EvaluatedItem] = []
    conflicts_by_rule: dict[str, int] = defaultdict(int)

    for item in items:
        by_diff_groups[item.difficulty].append(item)
        by_rule_groups[item.rule_key].append(item)
        if item.is_ood_rules:
            ood.append(item)
        else:
            in_dist.append(item)
        for conflict in item.conflicts:
            tag = str(conflict.get("rule_id") or conflict.get("rule") or "unknown")
            conflicts_by_rule[tag] += 1

    ordered_difficulties = [d for d in DIFFICULTY_ORDER if d in by_diff_groups]
    extra_difficulties = sorted(d for d in by_diff_groups if d not in ordered_difficulties)
    by_difficulty = {
        diff: _summarize_group(by_diff_groups[diff])
        for diff in (*ordered_difficulties, *extra_difficulties)
    }

    # Order rules: classic first, then in-distribution alphabetically, then OOD
    def _rule_sort_key(rk: str) -> tuple[int, int, str]:
        group = by_rule_groups[rk]
        is_ood = 1 if any(i.is_ood_rules for i in group) else 0
        is_non_classic = 0 if rk == "classic" else 1
        return (is_ood, is_non_classic, rk)

    by_rule = {
        rk: _summarize_group(by_rule_groups[rk])
        for rk in sorted(by_rule_groups, key=_rule_sort_key)
    }

    return {
        "overall": _summarize_group(items),
        "by_difficulty": by_difficulty,
        "by_rule": by_rule,
        "in_distribution": _summarize_group(in_dist),
        "ood_rules": _summarize_group(ood),
        "conflicts_by_rule": dict(sorted(conflicts_by_rule.items())),
    }
