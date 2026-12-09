"""Core benchmark data contracts, adapter ABC, and robust grid extraction."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from rules.prompts import render_rule_prompt

_FENCED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_-]*)\n?(.*?)```", re.DOTALL)
_FLAT_81_RE = re.compile(r"(?<![0-9.])([0-9.]{81})(?![0-9.])")
_DIVIDER_LINE_RE = re.compile(r"^[\s\-+=|_─━┃┏┓┗┛┣┫┳┻╋*:#~]+$")
_GRID_CELL_RE = re.compile(r"[0-9.]")
_STRIP_PUNCT_TRANS = str.maketrans("", "", " \t\r\n|,;:-+='\"[](){}")


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    """Single Sudoku evaluation item with rule conditioning metadata."""

    puzzle_id: str
    puzzle: str
    solution: str
    rule_ids: tuple[str, ...]
    rule_key: str
    rule_prompt: str
    difficulty: str
    is_ood_rules: bool = False

    @classmethod
    def from_puzzle_record(cls, record: Any) -> BenchmarkTask:
        """Convert a dataset_pipeline.storage.PuzzleRecord (or mapping) to BenchmarkTask."""
        if isinstance(record, dict):
            raw_rules = tuple(record["rule_ids"])
            pid = record.get("puzzle_id") or record.get("id")
            prompt = str(record.get("rule_prompt") or "") or render_rule_prompt(raw_rules)
            return cls(
                puzzle_id=str(pid),
                puzzle=str(record["puzzle"]),
                solution=str(record["solution"]),
                rule_ids=raw_rules,
                rule_key=str(record["rule_key"]),
                rule_prompt=prompt,
                difficulty=str(record["difficulty"]),
                is_ood_rules=bool(record.get("is_ood_rules", False)),
            )
        pid = getattr(record, "puzzle_id", None)
        if pid is None:
            pid = record.id
        rule_ids = tuple(record.rule_ids)
        prompt = str(getattr(record, "rule_prompt", "") or "") or render_rule_prompt(rule_ids)
        return cls(
            puzzle_id=str(pid),
            puzzle=str(record.puzzle),
            solution=str(record.solution),
            rule_ids=rule_ids,
            rule_key=str(record.rule_key),
            rule_prompt=prompt,
            difficulty=str(record.difficulty),
            is_ood_rules=bool(getattr(record, "is_ood_rules", False)),
        )


@dataclass(slots=True)
class Prediction:
    """Model output for a single BenchmarkTask."""

    puzzle_id: str
    predicted_grid: str | None
    latency_ms: float
    parse_ok: bool
    raw_output: str | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class SudokuModelAdapter(ABC):
    """Abstract interface implemented by all benchmarked solvers and models."""

    adapter_type: str = "custom"
    model_name: str = "unknown"

    @abstractmethod
    def solve_one(self, task: BenchmarkTask) -> Prediction:
        """Solve a single Sudoku task."""

    def solve_batch(self, tasks: Sequence[BenchmarkTask]) -> list[Prediction]:
        """Solve a batch of tasks. Subclasses may override for concurrency/batching."""
        return [self.solve_one(task) for task in tasks]

    def close(self) -> None:  # noqa: B027
        """Release any held resources (HTTP pools, subprocesses, file handles)."""

    def __enter__(self) -> SudokuModelAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _normalize_81(raw: str) -> str | None:
    """Normalize an 81-char grid string (`.` -> `0`); return None if invalid."""
    if len(raw) != 81:
        return None
    normalized = raw.replace(".", "0")
    if not all("0" <= ch <= "9" for ch in normalized):
        return None
    return normalized


def _extract_9x9_rows_with_end(segment: str) -> tuple[str, int] | None:
    """Extract the last 9x9 grid block (allowing pipes/spaces/dividers) and its end offset."""
    lines = segment.splitlines(keepends=True)
    # Track candidate 9-cell rows with their character end positions, skipping divider lines.
    # Reset contiguous run only on non-divider lines that do NOT have 9 grid characters.
    candidates: list[tuple[str, int]] = []
    run: list[tuple[str, int]] = []
    offset = 0

    for line in lines:
        end_pos = offset + len(line)
        offset = end_pos
        stripped = line.strip()
        if not stripped or _DIVIDER_LINE_RE.match(stripped):
            continue

        # Reject lines that have alphabetic words mixed with digits (e.g., "Row 1: ..." is ok
        # only if digits excluding a single row label? No—keep strict: strip optional
        # leading "R1:" / "Row 1:" only? Better: extract digits/dots when line has no long prose).
        cells = _GRID_CELL_RE.findall(stripped)
        has_letters = any(ch.isalpha() for ch in stripped)
        if len(cells) == 9 and not has_letters:
            run.append(("".join(cells), end_pos))
            if len(run) == 9:
                grid = _normalize_81("".join(row for row, _ in run))
                if grid is not None:
                    candidates.append((grid, run[-1][1]))
                run = run[1:]
        else:
            run = []

    if candidates:
        return candidates[-1]
    return None


def _extract_from_segment(segment: str) -> str | None:
    """Extract an 81-char Sudoku grid from a text segment, preferring the latest grid."""
    if not segment:
        return None

    best_grid: str | None = None
    best_end = -1

    # 1) Contiguous 81-char strings (prefer latest occurrence in segment)
    for match in _FLAT_81_RE.finditer(segment):
        grid = _normalize_81(match.group(1))
        if grid is not None and match.end() >= best_end:
            best_grid = grid
            best_end = match.end()

    # 2) Formatted 9x9 rows with spaces, pipes, commas, and box dividers
    rows_match = _extract_9x9_rows_with_end(segment)
    if rows_match is not None:
        grid, end_pos = rows_match
        if end_pos >= best_end:
            best_grid = grid
            best_end = end_pos

    if best_grid is not None:
        return best_grid

    # 3) Fallback: segment is purely a grid with whitespace/JSON/delimiter punctuation
    compact = segment.translate(_STRIP_PUNCT_TRANS)
    return _normalize_81(compact)


def extract_grid_from_text(text: str | None) -> str | None:
    """Extract an 81-char normalized Sudoku grid (`0` for blanks) from arbitrary model output.

    Supports:
    - Markdown fenced code blocks (prefers the last valid block, e.g. after CoT reasoning)
    - Raw 81-character digit/dot strings
    - Formatted 9x9 grids with spaces, pipes, commas, and horizontal box dividers
    - Compact JSON arrays of 81 digits or 9 row strings
    """
    if not text or not isinstance(text, str):
        return None

    # Prefer fenced code blocks from last to first (CoT often echoes the puzzle earlier)
    fenced_blocks = _FENCED_BLOCK_RE.findall(text)
    for block in reversed(fenced_blocks):
        extracted = _extract_from_segment(block)
        if extracted is not None:
            return extracted

    return _extract_from_segment(text)
