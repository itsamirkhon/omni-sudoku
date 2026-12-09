"""Rule-aware validation and conflict diagnostics for multi-variant Sudoku."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from rules.registry import HYPER_WINDOWS, normalize_rule_ids


@dataclass(frozen=True)
class RuleConflict:
    """Single rule-tagged constraint violation between two cells (or an invalid cell)."""

    rule_id: str
    channel: str
    cells: tuple[int, int]
    digit: int
    message: str

    @property
    def rule(self) -> str:
        """Alias for rule_id for downstream convenience."""
        return self.rule_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule": self.rule_id,
            "channel": self.channel,
            "cells": [self.cells[0], self.cells[1]],
            "digit": self.digit,
            "message": self.message,
        }


def _parse_grid_values(grid: str | Sequence[int]) -> list[int]:
    if isinstance(grid, str):
        cleaned = "".join(grid.split()).replace(".", "0")
        if len(cleaned) != 81 or any(ch not in "0123456789" for ch in cleaned):
            raise ValueError(
                f"Grid string must have 81 digits in 0-9 (got length {len(cleaned)})."
            )
        return [ord(ch) - 48 for ch in cleaned]

    values = [int(v) for v in grid]
    if len(values) != 81 or any(v < 0 or v > 9 for v in values):
        raise ValueError("Grid sequence must have 81 integers in range 0..9.")
    return values


def _cell_label(idx: int) -> str:
    r, c = divmod(idx, 9)
    return f"R{r + 1}C{c + 1}"


def find_rule_conflicts(
    grid: str | Sequence[int],
    rule_ids: Iterable[str] | str,
) -> list[RuleConflict]:
    """Return every rule-tagged conflict among filled (1..9) cells for the active rule set."""
    values = _parse_grid_values(grid)
    active = set(normalize_rule_ids(rule_ids))

    cell_hyper_window = [-1] * 81
    for win_idx, window in enumerate(HYPER_WINDOWS):
        for cell in window:
            cell_hyper_window[cell] = win_idx

    conflicts: list[RuleConflict] = []

    for i in range(81):
        d = values[i]
        if d == 0:
            continue
        r1, c1 = divmod(i, 9)
        b1 = (r1 // 3) * 3 + (c1 // 3)

        for j in range(i + 1, 81):
            if values[j] != d:
                continue
            r2, c2 = divmod(j, 9)
            b2 = (r2 // 3) * 3 + (c2 // 3)
            dr = abs(r1 - r2)
            dc = abs(c1 - c2)
            lbl_i = _cell_label(i)
            lbl_j = _cell_label(j)

            if r1 == r2:
                conflicts.append(
                    RuleConflict(
                        rule_id="classic",
                        channel="same_row",
                        cells=(i, j),
                        digit=d,
                        message=f"Duplicate digit {d} in row {r1 + 1} ({lbl_i}, {lbl_j}).",
                    )
                )
            if c1 == c2:
                conflicts.append(
                    RuleConflict(
                        rule_id="classic",
                        channel="same_col",
                        cells=(i, j),
                        digit=d,
                        message=f"Duplicate digit {d} in column {c1 + 1} ({lbl_i}, {lbl_j}).",
                    )
                )
            if b1 == b2:
                conflicts.append(
                    RuleConflict(
                        rule_id="classic",
                        channel="same_box",
                        cells=(i, j),
                        digit=d,
                        message=f"Duplicate digit {d} in box {b1 + 1} ({lbl_i}, {lbl_j}).",
                    )
                )

            if "diagonal" in active:
                if r1 == c1 and r2 == c2:
                    conflicts.append(
                        RuleConflict(
                            rule_id="diagonal",
                            channel="main_diag",
                            cells=(i, j),
                            digit=d,
                            message=f"Duplicate digit {d} on main diagonal ({lbl_i}, {lbl_j}).",
                        )
                    )
                if r1 + c1 == 8 and r2 + c2 == 8:
                    conflicts.append(
                        RuleConflict(
                            rule_id="diagonal",
                            channel="anti_diag",
                            cells=(i, j),
                            digit=d,
                            message=f"Duplicate digit {d} on anti-diagonal ({lbl_i}, {lbl_j}).",
                        )
                    )

            if (
                "hyper" in active
                and cell_hyper_window[i] != -1
                and cell_hyper_window[i] == cell_hyper_window[j]
            ):
                conflicts.append(
                    RuleConflict(
                        rule_id="hyper",
                        channel="hyper_window",
                        cells=(i, j),
                        digit=d,
                        message=(
                            f"Duplicate digit {d} in hyper window "
                            f"{cell_hyper_window[i] + 1} ({lbl_i}, {lbl_j})."
                        ),
                    )
                )

            if "anti_king" in active and max(dr, dc) == 1:
                conflicts.append(
                    RuleConflict(
                        rule_id="anti_king",
                        channel="anti_king",
                        cells=(i, j),
                        digit=d,
                        message=f"Anti-King violation for digit {d} ({lbl_i}, {lbl_j}).",
                    )
                )

            if "anti_knight" in active and ((dr == 1 and dc == 2) or (dr == 2 and dc == 1)):
                conflicts.append(
                    RuleConflict(
                        rule_id="anti_knight",
                        channel="anti_knight",
                        cells=(i, j),
                        digit=d,
                        message=f"Anti-Knight violation for digit {d} ({lbl_i}, {lbl_j}).",
                    )
                )

    return conflicts


def check_clues_preserved(
    puzzle: str,
    predicted: str | None,
) -> tuple[bool, list[int]]:
    """Check whether all given non-zero clues in `puzzle` match `predicted`."""
    p_vals = _parse_grid_values(puzzle)
    clue_indices = [idx for idx, val in enumerate(p_vals) if val != 0]

    if not predicted:
        return (len(clue_indices) == 0, clue_indices)

    try:
        pred_vals = _parse_grid_values(predicted)
    except ValueError:
        return (False, clue_indices)

    mismatches = [idx for idx in clue_indices if pred_vals[idx] != p_vals[idx]]
    return (len(mismatches) == 0, mismatches)


def is_valid_solution(
    grid: str | Sequence[int],
    rule_ids: Iterable[str] | str,
    puzzle: str | None = None,
) -> bool:
    """Return True iff `grid` is filled (1-9), satisfies all active rules, and preserves clues."""
    try:
        values = _parse_grid_values(grid)
    except ValueError:
        return False

    if any(v == 0 for v in values):
        return False

    if puzzle is not None:
        pred_str = "".join(str(v) for v in values)
        preserved, _ = check_clues_preserved(puzzle, pred_str)
        if not preserved:
            return False

    return len(find_rule_conflicts(values, rule_ids)) == 0
