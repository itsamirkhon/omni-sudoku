"""Dual SQLite + NPZ storage layer and DatasetStore query/sampling interface."""

from __future__ import annotations

import json
import os
import random
import sqlite3
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rules.prompts import render_rule_prompt
from rules.registry import RULE_ORDER, encode_rule_mask, normalize_rule_ids
from solver_generator.board import DIFFICULTY_TO_ID, grid_to_array

_SORT_COLUMN_MAP: dict[str, str] = {
    "id": "id",
    "split": "split",
    "rule_key": "rule_key",
    "difficulty": "difficulty_id",
    "difficulty_id": "difficulty_id",
    "difficulty_score": "difficulty_score",
    "num_clues": "num_clues",
    "clue_count": "num_clues",
    "solve_nodes": "solve_nodes",
    "backtracks": "backtracks",
    "solve_backtracks": "backtracks",
}


def default_artifacts_dir() -> Path:
    """Return the default artifacts directory (`01_data/artifacts`)."""
    return Path(__file__).resolve().parent.parent / "artifacts"


@dataclass(frozen=True)
class PuzzleRecord:
    """Single persisted Sudoku puzzle record with rule and solver metadata."""

    id: str
    split: str
    puzzle: str
    solution: str
    rule_ids: tuple[str, ...]
    rule_key: str
    rule_mask: tuple[int, ...]
    rule_mask_int: int
    is_ood_rules: bool
    difficulty: str
    difficulty_id: int
    difficulty_score: float
    num_clues: int
    solve_nodes: int
    backtracks: int
    naked_singles: int
    hidden_singles: int
    solved_by_logic_only: bool
    source: str
    solution_canonical_hash: str
    rule_prompt: str = ""

    @property
    def puzzle_id(self) -> str:
        return self.id

    @property
    def clue_count(self) -> int:
        return self.num_clues

    @property
    def solve_backtracks(self) -> int:
        return self.backtracks

    def to_dict(self) -> dict[str, Any]:
        prompt = self.rule_prompt or render_rule_prompt(self.rule_ids)
        return {
            "id": self.id,
            "puzzle_id": self.id,
            "split": self.split,
            "puzzle": self.puzzle,
            "solution": self.solution,
            "rule_ids": list(self.rule_ids),
            "rule_key": self.rule_key,
            "rule_mask": list(self.rule_mask),
            "rule_mask_int": int(self.rule_mask_int),
            "rule_prompt": prompt,
            "is_ood_rules": bool(self.is_ood_rules),
            "difficulty": self.difficulty,
            "difficulty_id": int(self.difficulty_id),
            "difficulty_score": float(self.difficulty_score),
            "num_clues": int(self.num_clues),
            "clue_count": int(self.num_clues),
            "solve_nodes": int(self.solve_nodes),
            "backtracks": int(self.backtracks),
            "solve_backtracks": int(self.backtracks),
            "naked_singles": int(self.naked_singles),
            "hidden_singles": int(self.hidden_singles),
            "solved_by_logic_only": bool(self.solved_by_logic_only),
            "source": self.source,
            "solution_canonical_hash": self.solution_canonical_hash,
        }


def _row_to_record(row: sqlite3.Row) -> PuzzleRecord:
    rule_ids = tuple(json.loads(row["rule_ids_json"]))
    rule_mask = tuple(int(v) for v in json.loads(row["rule_mask_json"]))
    return PuzzleRecord(
        id=str(row["id"]),
        split=str(row["split"]),
        puzzle=str(row["puzzle"]),
        solution=str(row["solution"]),
        rule_ids=rule_ids,
        rule_key=str(row["rule_key"]),
        rule_mask=rule_mask,
        rule_mask_int=int(row["rule_mask_int"]),
        is_ood_rules=bool(row["is_ood_rules"]),
        difficulty=str(row["difficulty"]),
        difficulty_id=int(row["difficulty_id"]),
        difficulty_score=float(row["difficulty_score"]),
        num_clues=int(row["num_clues"]),
        solve_nodes=int(row["solve_nodes"]),
        backtracks=int(row["backtracks"]),
        naked_singles=int(row["naked_singles"]),
        hidden_singles=int(row["hidden_singles"]),
        solved_by_logic_only=bool(row["solved_by_logic_only"]),
        source=str(row["source"]),
        solution_canonical_hash=str(row["solution_canonical_hash"]),
        rule_prompt=str(row["rule_prompt"] or ""),
    )


def _write_npz_atomic(records: Sequence[PuzzleRecord], target_path: Path) -> None:
    """Atomically write a split NPZ tensor file matching SQLite records."""
    ordered = sorted(records, key=lambda r: r.id)
    n = len(ordered)
    if n == 0:
        ids = np.array([], dtype="<U1")
        puzzles = np.zeros((0, 81), dtype=np.uint8)
        solutions = np.zeros((0, 81), dtype=np.uint8)
        rule_masks = np.zeros((0, len(RULE_ORDER)), dtype=np.uint8)
        rule_mask_ints = np.zeros((0,), dtype=np.uint8)
        difficulty_ids = np.zeros((0,), dtype=np.uint8)
        clue_counts = np.zeros((0,), dtype=np.uint8)
        is_ood_rules = np.zeros((0,), dtype=np.uint8)
    else:
        ids = np.array([r.id for r in ordered], dtype=str)
        puzzles = np.stack([grid_to_array(r.puzzle) for r in ordered], axis=0).astype(np.uint8)
        solutions = np.stack([grid_to_array(r.solution) for r in ordered], axis=0).astype(np.uint8)
        rule_masks = np.stack(
            [encode_rule_mask(r.rule_ids) for r in ordered], axis=0
        ).astype(np.uint8)
        rule_mask_ints = np.array([r.rule_mask_int for r in ordered], dtype=np.uint8)
        difficulty_ids = np.array(
            [DIFFICULTY_TO_ID.get(r.difficulty, r.difficulty_id) for r in ordered],
            dtype=np.uint8,
        )
        clue_counts = np.array([r.num_clues for r in ordered], dtype=np.uint8)
        is_ood_rules = np.array([1 if r.is_ood_rules else 0 for r in ordered], dtype=np.uint8)

    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, suffix=".tmp.npz")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            ids=ids,
            puzzles=puzzles,
            solutions=solutions,
            rule_masks=rule_masks,
            rule_mask_ints=rule_mask_ints,
            difficulty_ids=difficulty_ids,
            clue_counts=clue_counts,
            is_ood_rules=is_ood_rules,
        )
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_sqlite_atomic(
    records: Sequence[PuzzleRecord],
    report: dict[str, Any],
    target_path: Path,
) -> None:
    """Atomically write indexed SQLite dataset store with WAL enabled."""
    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, suffix=".tmp.sqlite")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        conn = sqlite3.connect(tmp_path)
        try:
            conn.execute("PRAGMA journal_mode=DELETE;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(
                """
                CREATE TABLE puzzles (
                    id TEXT PRIMARY KEY,
                    split TEXT NOT NULL,
                    puzzle TEXT NOT NULL,
                    solution TEXT NOT NULL,
                    rule_ids_json TEXT NOT NULL,
                    rule_key TEXT NOT NULL,
                    rule_mask_json TEXT NOT NULL,
                    rule_mask_int INTEGER NOT NULL,
                    is_ood_rules INTEGER NOT NULL,
                    difficulty TEXT NOT NULL,
                    difficulty_id INTEGER NOT NULL,
                    difficulty_score REAL NOT NULL,
                    num_clues INTEGER NOT NULL,
                    solve_nodes INTEGER NOT NULL,
                    backtracks INTEGER NOT NULL,
                    naked_singles INTEGER NOT NULL,
                    hidden_singles INTEGER NOT NULL,
                    solved_by_logic_only INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    solution_canonical_hash TEXT NOT NULL,
                    rule_prompt TEXT NOT NULL
                );
                CREATE TABLE metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE INDEX idx_puzzles_split ON puzzles(split);
                CREATE INDEX idx_puzzles_rule_key ON puzzles(rule_key);
                CREATE INDEX idx_puzzles_difficulty ON puzzles(difficulty);
                CREATE INDEX idx_puzzles_ood ON puzzles(is_ood_rules);
                CREATE INDEX idx_puzzles_clues ON puzzles(num_clues);
                CREATE INDEX idx_puzzles_hash ON puzzles(solution_canonical_hash);
                """
            )

            ordered = sorted(records, key=lambda r: r.id)
            prompt_cache: dict[tuple[str, ...], str] = {}
            rows = []
            for r in ordered:
                norm_rules = normalize_rule_ids(r.rule_ids)
                prompt = r.rule_prompt or prompt_cache.setdefault(
                    norm_rules, render_rule_prompt(norm_rules)
                )
                rows.append(
                    (
                        r.id,
                        r.split,
                        r.puzzle,
                        r.solution,
                        json.dumps(list(norm_rules)),
                        r.rule_key,
                        json.dumps(list(r.rule_mask)),
                        int(r.rule_mask_int),
                        1 if r.is_ood_rules else 0,
                        r.difficulty,
                        int(r.difficulty_id),
                        float(r.difficulty_score),
                        int(r.num_clues),
                        int(r.solve_nodes),
                        int(r.backtracks),
                        int(r.naked_singles),
                        int(r.hidden_singles),
                        1 if r.solved_by_logic_only else 0,
                        r.source,
                        r.solution_canonical_hash,
                        prompt,
                    )
                )

            conn.executemany(
                """
                INSERT INTO puzzles (
                    id, split, puzzle, solution, rule_ids_json, rule_key,
                    rule_mask_json, rule_mask_int, is_ood_rules,
                    difficulty, difficulty_id, difficulty_score,
                    num_clues, solve_nodes, backtracks, naked_singles,
                    hidden_singles, solved_by_logic_only, source,
                    solution_canonical_hash, rule_prompt
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                ("dataset_report", json.dumps(report)),
            )
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                ("schema_version", "1"),
            )
            conn.commit()
        finally:
            conn.close()

        # Remove stale WAL/SHM sidecars if replacing an existing DB
        for suffix in ("-wal", "-shm"):
            Path(f"{target_path}{suffix}").unlink(missing_ok=True)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_dataset_artifacts(
    records: Sequence[PuzzleRecord],
    report: dict[str, Any],
    output_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Atomically write dataset.sqlite, train/val/test.npz, and dataset_report.json."""
    out = Path(output_dir) if output_dir is not None else default_artifacts_dir()
    out.mkdir(parents=True, exist_ok=True)

    by_split: dict[str, list[PuzzleRecord]] = {"train": [], "val": [], "test": []}
    for rec in records:
        if rec.split not in by_split:
            raise ValueError(f"Unknown split {rec.split!r} on puzzle {rec.id!r}.")
        by_split[rec.split].append(rec)

    sqlite_path = out / "dataset.sqlite"
    train_npz = out / "train.npz"
    val_npz = out / "val.npz"
    test_npz = out / "test.npz"
    report_path = out / "dataset_report.json"

    _write_sqlite_atomic(records, report, sqlite_path)
    _write_npz_atomic(by_split["train"], train_npz)
    _write_npz_atomic(by_split["val"], val_npz)
    _write_npz_atomic(by_split["test"], test_npz)

    fd, tmp_report = tempfile.mkstemp(dir=out, suffix=".tmp.json")
    os.close(fd)
    tmp_report_path = Path(tmp_report)
    try:
        tmp_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_report_path, report_path)
    except Exception:
        tmp_report_path.unlink(missing_ok=True)
        raise

    return {
        "sqlite": sqlite_path,
        "train_npz": train_npz,
        "val_npz": val_npz,
        "test_npz": test_npz,
        "report": report_path,
    }


class DatasetStore:
    """Read-only SQLite interface for querying, auditing, and sampling Sudoku puzzles."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path is None:
            resolved = default_artifacts_dir() / "dataset.sqlite"
        else:
            candidate = Path(db_path)
            resolved = candidate / "dataset.sqlite" if candidate.is_dir() else candidate
        self.db_path: Path = resolved

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def exists(self) -> bool:
        if not self.db_path.is_file():
            return False
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='puzzles'"
                ).fetchone()
                return row is not None
        except sqlite3.Error:
            return False

    def get_audit_report(self) -> dict[str, Any]:
        if not self.exists():
            return {}
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM metadata WHERE key = 'dataset_report'"
            ).fetchone()
            if row is not None:
                return dict(json.loads(row["value"]))
        report_file = self.db_path.parent / "dataset_report.json"
        if report_file.is_file():
            return dict(json.loads(report_file.read_text(encoding="utf-8")))
        return {}

    def get_puzzle(self, puzzle_id: str) -> PuzzleRecord | None:
        if not self.exists():
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM puzzles WHERE id = ?",
                (puzzle_id,),
            ).fetchone()
            return _row_to_record(row) if row is not None else None

    def get_puzzles_by_ids(self, puzzle_ids: Sequence[str]) -> dict[str, PuzzleRecord]:
        if not puzzle_ids or not self.exists():
            return {}
        unique_ids = list(dict.fromkeys(str(pid) for pid in puzzle_ids))
        result: dict[str, PuzzleRecord] = {}
        # Chunk to stay well under SQLite's parameter limit (999)
        chunk_size = 500
        with self._connect() as conn:
            for start in range(0, len(unique_ids), chunk_size):
                chunk = unique_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT * FROM puzzles WHERE id IN ({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    rec = _row_to_record(row)
                    result[rec.id] = rec
        return result

    def query_puzzles(
        self,
        split: str | None = None,
        rule_key: str | None = None,
        difficulty: str | None = None,
        is_ood_rules: bool | None = None,
        min_clues: int | None = None,
        max_clues: int | None = None,
        search: str | None = None,
        sort_by: str = "id",
        sort_dir: str = "asc",
        page: int = 1,
        page_size: int = 25,
    ) -> tuple[list[PuzzleRecord], int]:
        if not self.exists():
            return [], 0

        sort_col = _SORT_COLUMN_MAP.get(sort_by)
        if sort_col is None:
            raise ValueError(
                f"Invalid sort_by {sort_by!r}. Allowed: {sorted(_SORT_COLUMN_MAP)}."
            )
        direction = sort_dir.lower()
        if direction not in ("asc", "desc"):
            raise ValueError(f"Invalid sort_dir {sort_dir!r}. Expected 'asc' or 'desc'.")

        page = max(1, int(page))
        page_size = max(1, min(500, int(page_size)))

        clauses: list[str] = []
        params: list[Any] = []

        if split is not None:
            clauses.append("split = ?")
            params.append(split)
        if rule_key is not None:
            clauses.append("rule_key = ?")
            params.append(rule_key)
        if difficulty is not None:
            clauses.append("difficulty = ?")
            params.append(difficulty)
        if is_ood_rules is not None:
            clauses.append("is_ood_rules = ?")
            params.append(1 if is_ood_rules else 0)
        if min_clues is not None:
            clauses.append("num_clues >= ?")
            params.append(int(min_clues))
        if max_clues is not None:
            clauses.append("num_clues <= ?")
            params.append(int(max_clues))
        if search:
            like = f"%{search}%"
            clauses.append("(id LIKE ? OR source LIKE ? OR rule_key LIKE ?)")
            params.extend([like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = f"ORDER BY {sort_col} {direction.upper()}, id ASC"
        offset = (page - 1) * page_size

        with self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM puzzles {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row is not None else 0

            rows = conn.execute(
                f"SELECT * FROM puzzles {where_sql} {order_sql} LIMIT ? OFFSET ?",
                [*params, page_size, offset],
            ).fetchall()

        return [_row_to_record(row) for row in rows], total

    def sample_for_benchmark(
        self,
        split: str | None = "test",
        rule_key: str | None = None,
        difficulty: str | None = None,
        is_ood_rules: bool | None = None,
        limit: int = 50,
        stratified: bool = True,
        seed: int = 42,
    ) -> list[PuzzleRecord]:
        """Select puzzles for benchmarking; `limit <= 0` returns all matching puzzles."""
        if not self.exists():
            return []

        clauses: list[str] = []
        params: list[Any] = []
        if split is not None:
            clauses.append("split = ?")
            params.append(split)
        if rule_key is not None:
            clauses.append("rule_key = ?")
            params.append(rule_key)
        if difficulty is not None:
            clauses.append("difficulty = ?")
            params.append(difficulty)
        if is_ood_rules is not None:
            clauses.append("is_ood_rules = ?")
            params.append(1 if is_ood_rules else 0)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM puzzles {where_sql} ORDER BY id ASC",
                params,
            ).fetchall()

        records = [_row_to_record(row) for row in rows]
        if not records:
            return []
        if limit is None or limit <= 0 or limit >= len(records):
            return records

        rng = random.Random(seed)
        if not stratified:
            shuffled = records[:]
            rng.shuffle(shuffled)
            return sorted(shuffled[:limit], key=lambda r: r.id)

        strata: dict[tuple[str, str], list[PuzzleRecord]] = defaultdict(list)
        for rec in records:
            strata[(rec.rule_key, rec.difficulty)].append(rec)

        keys = sorted(strata.keys())
        for key in keys:
            rng.shuffle(strata[key])

        selected: list[PuzzleRecord] = []
        idx_map = {key: 0 for key in keys}
        while len(selected) < limit:
            progressed = False
            for key in keys:
                if len(selected) >= limit:
                    break
                pos = idx_map[key]
                bucket = strata[key]
                if pos < len(bucket):
                    selected.append(bucket[pos])
                    idx_map[key] = pos + 1
                    progressed = True
            if not progressed:
                break

        return sorted(selected, key=lambda r: r.id)
