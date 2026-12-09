"""SQLite persistence for benchmark evaluation runs and per-puzzle predictions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dataset_pipeline.storage import default_artifacts_dir

from benchmark_core.adapters import sanitize_adapter_config
from benchmark_core.metrics import EvaluatedItem

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    adapter_type TEXT NOT NULL,
    adapter_config_json TEXT NOT NULL,
    split TEXT NOT NULL,
    filter_json TEXT NOT NULL,
    status TEXT NOT NULL,
    total_tasks INTEGER NOT NULL,
    completed_tasks INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS eval_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    puzzle_id TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    rule_key TEXT NOT NULL,
    is_ood_rules INTEGER NOT NULL,
    predicted_grid TEXT,
    parse_ok INTEGER NOT NULL,
    exact_match INTEGER NOT NULL,
    clues_preserved INTEGER NOT NULL,
    clue_violations_json TEXT NOT NULL,
    constraint_valid INTEGER NOT NULL,
    blank_cells INTEGER NOT NULL,
    correct_blank_cells INTEGER NOT NULL,
    cell_accuracy REAL NOT NULL,
    conflict_count INTEGER NOT NULL,
    conflicts_json TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    raw_output TEXT,
    error TEXT,
    UNIQUE(run_id, puzzle_id)
);

CREATE INDEX IF NOT EXISTS idx_eval_predictions_run_id
    ON eval_predictions(run_id);
CREATE INDEX IF NOT EXISTS idx_eval_predictions_run_exact
    ON eval_predictions(run_id, exact_match);
CREATE INDEX IF NOT EXISTS idx_eval_predictions_run_rule
    ON eval_predictions(run_id, rule_key);
CREATE INDEX IF NOT EXISTS idx_eval_predictions_run_diff
    ON eval_predictions(run_id, difficulty);
"""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "model_name": row["model_name"],
        "adapter_type": row["adapter_type"],
        "adapter_config": (
            json.loads(row["adapter_config_json"]) if row["adapter_config_json"] else {}
        ),
        "split": row["split"],
        "filters": json.loads(row["filter_json"]) if row["filter_json"] else {},
        "status": row["status"],
        "total_tasks": int(row["total_tasks"]),
        "completed_tasks": int(row["completed_tasks"]),
        "metrics": json.loads(row["metrics_json"]) if row["metrics_json"] else None,
        "error": row["error"],
        "created_at": row["created_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }


def _row_to_prediction(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "puzzle_id": row["puzzle_id"],
        "difficulty": row["difficulty"],
        "rule_key": row["rule_key"],
        "is_ood_rules": bool(row["is_ood_rules"]),
        "predicted_grid": row["predicted_grid"],
        "parse_ok": bool(row["parse_ok"]),
        "exact_match": bool(row["exact_match"]),
        "clues_preserved": bool(row["clues_preserved"]),
        "clue_violation_indices": json.loads(row["clue_violations_json"]),
        "constraint_valid": bool(row["constraint_valid"]),
        "blank_cells": int(row["blank_cells"]),
        "correct_blank_cells": int(row["correct_blank_cells"]),
        "cell_accuracy": float(row["cell_accuracy"]),
        "conflict_count": int(row["conflict_count"]),
        "conflicts": json.loads(row["conflicts_json"]),
        "latency_ms": float(row["latency_ms"]),
        "raw_output": row["raw_output"],
        "error": row["error"],
    }


class RunStore:
    """Thread-safe SQLite store (WAL mode) for benchmark runs and predictions."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = (
            Path(db_path) if db_path is not None else default_artifacts_dir() / "runs.sqlite"
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def create_run(
        self,
        *,
        model_name: str,
        adapter_type: str,
        adapter_config: dict[str, Any] | None = None,
        split: str | None = "test",
        filters: dict[str, Any] | None = None,
        total_tasks: int = 0,
        status: str = "queued",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        rid = run_id or uuid.uuid4().hex[:12]
        split_label = str(split) if split else "all"
        safe_config = sanitize_adapter_config(adapter_config)
        if isinstance(safe_config.get("predictions_by_id"), dict):
            safe_config["predictions_count"] = len(safe_config.pop("predictions_by_id"))

        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    run_id, model_name, adapter_type, adapter_config_json,
                    split, filter_json, status, total_tasks, completed_tasks,
                    metrics_json, error, created_at, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, ?, NULL, NULL)
                """,
                (
                    rid,
                    model_name,
                    adapter_type,
                    json.dumps(safe_config, sort_keys=True),
                    split_label,
                    json.dumps(filters or {}, sort_keys=True),
                    status,
                    int(total_tasks),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM eval_runs WHERE run_id = ?", (rid,)).fetchone()
        assert row is not None
        return _row_to_run(row)

    def save_predictions_batch(self, run_id: str, items: Sequence[EvaluatedItem]) -> None:
        if not items:
            return
        rows = [
            (
                run_id,
                item.puzzle_id,
                item.difficulty,
                item.rule_key,
                1 if item.is_ood_rules else 0,
                item.predicted_grid,
                1 if item.parse_ok else 0,
                1 if item.exact_match else 0,
                1 if item.clues_preserved else 0,
                json.dumps(item.clue_violation_indices),
                1 if item.constraint_valid else 0,
                int(item.blank_cells),
                int(item.correct_blank_cells),
                float(item.cell_accuracy),
                int(item.conflict_count),
                json.dumps(item.conflicts),
                float(item.latency_ms),
                item.raw_output,
                item.error,
            )
            for item in items
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO eval_predictions (
                    run_id, puzzle_id, difficulty, rule_key, is_ood_rules,
                    predicted_grid, parse_ok, exact_match, clues_preserved,
                    clue_violations_json, constraint_valid, blank_cells,
                    correct_blank_cells, cell_accuracy, conflict_count,
                    conflicts_json, latency_ms, raw_output, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        completed_tasks: int | None = None,
        total_tasks: int | None = None,
        metrics: dict[str, Any] | None = None,
        error: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> None:
        updates: list[str] = []
        params: list[Any] = []

        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if completed_tasks is not None:
            updates.append("completed_tasks = ?")
            params.append(int(completed_tasks))
        if total_tasks is not None:
            updates.append("total_tasks = ?")
            params.append(int(total_tasks))
        if metrics is not None:
            updates.append("metrics_json = ?")
            params.append(json.dumps(metrics))
        if error is not None:
            updates.append("error = ?")
            params.append(error)
        if started_at is not None:
            updates.append("started_at = ?")
            params.append(started_at)
        if finished_at is not None:
            updates.append("finished_at = ?")
            params.append(finished_at)

        if not updates:
            return
        params.append(run_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE eval_runs SET {', '.join(updates)} WHERE run_id = ?",
                params,
            )

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 1000))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [_row_to_run(row) for row in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
        return _row_to_run(row) if row is not None else None

    def delete_run(self, run_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM eval_runs WHERE run_id = ?", (run_id,))
        return cur.rowcount > 0

    def query_predictions(
        self,
        run_id: str,
        outcome: str | None = None,
        rule_key: str | None = None,
        difficulty: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[list[dict[str, Any]], int]:
        safe_page = max(1, int(page))
        safe_page_size = max(1, min(int(page_size), 500))
        offset = (safe_page - 1) * safe_page_size

        clauses = ["run_id = ?"]
        params: list[Any] = [run_id]

        if outcome and outcome != "all":
            if outcome in ("solved", "exact"):
                clauses.append("exact_match = 1")
            elif outcome in ("failed", "wrong", "incorrect"):
                clauses.append("exact_match = 0")
            elif outcome in ("parse_error", "parse_fail"):
                clauses.append("parse_ok = 0")
            elif outcome == "clue_violation":
                clauses.append("clues_preserved = 0")
            elif outcome in ("constraint_violation", "conflicts", "conflict"):
                clauses.append("constraint_valid = 0")
            else:
                raise ValueError(f"Unsupported outcome filter: '{outcome}'")

        if rule_key:
            clauses.append("rule_key = ?")
            params.append(rule_key)
        if difficulty:
            clauses.append("difficulty = ?")
            params.append(difficulty)

        where_sql = " AND ".join(clauses)
        with self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM eval_predictions WHERE {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row is not None else 0

            rows = conn.execute(
                f"""
                SELECT * FROM eval_predictions
                WHERE {where_sql}
                ORDER BY exact_match ASC, conflict_count DESC, id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, safe_page_size, offset],
            ).fetchall()

        return [_row_to_prediction(row) for row in rows], total
