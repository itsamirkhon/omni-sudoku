"""Offline predictions file parser and adapter for .jsonl, .json, and .csv uploads."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from benchmark_core.protocol import (
    BenchmarkTask,
    Prediction,
    SudokuModelAdapter,
    extract_grid_from_text,
)

_ID_KEYS = ("puzzle_id", "id")
_PRED_KEYS = ("predicted_grid", "prediction", "solution", "grid", "output", "raw_output")


def _extract_entry(record: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    puzzle_id = None
    for key in _ID_KEYS:
        val = record.get(key)
        if val is not None and str(val).strip():
            puzzle_id = str(val).strip()
            break
    if not puzzle_id:
        raise ValueError("Each prediction record must include a non-empty `puzzle_id` or `id`.")

    raw_pred: str | None = None
    for key in _PRED_KEYS:
        val = record.get(key)
        if val is not None and str(val).strip():
            raw_pred = str(val)
            break

    raw_output = record.get("raw_output")
    if raw_output is None:
        raw_output = raw_pred

    latency_val = record.get("latency_ms", 0.0)
    try:
        latency_ms = float(latency_val) if latency_val not in (None, "") else 0.0
    except (TypeError, ValueError):
        latency_ms = 0.0

    return puzzle_id, {
        "puzzle_id": puzzle_id,
        "predicted_grid": raw_pred,
        "raw_output": str(raw_output) if raw_output is not None else None,
        "latency_ms": latency_ms,
        "error": str(record["error"]) if record.get("error") else None,
    }


def parse_predictions_bytes(content: bytes, filename: str) -> dict[str, dict[str, Any]]:
    """Parse uploaded `.jsonl`, `.json`, or `.csv` predictions into `{puzzle_id: entry}`."""
    if not content:
        raise ValueError("Predictions file is empty.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Predictions file must be UTF-8 encoded: {exc}") from exc

    ext = Path(filename or "").suffix.lower()
    if ext not in (".jsonl", ".json", ".csv"):
        stripped = text.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            ext = ".jsonl" if "\n" in stripped and not stripped.startswith("[") else ".json"
        else:
            ext = ".csv"

    parsed: dict[str, dict[str, Any]] = {}

    if ext == ".jsonl":
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on line {line_no}.")
            pid, entry = _extract_entry(obj)
            parsed[pid] = entry

    elif ext == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON file: {exc}") from exc

        if isinstance(data, dict) and isinstance(data.get("predictions"), list):
            data = data["predictions"]

        if isinstance(data, list):
            for idx, item in enumerate(data):
                if not isinstance(item, dict):
                    raise ValueError(f"Expected JSON object at index {idx}.")
                pid, entry = _extract_entry(item)
                parsed[pid] = entry
        elif isinstance(data, dict):
            for key, val in data.items():
                pid = str(key).strip()
                if not pid:
                    continue
                if isinstance(val, dict):
                    merged = {"puzzle_id": pid, **val}
                    _, entry = _extract_entry(merged)
                else:
                    raw_str = str(val) if val is not None else None
                    entry = {
                        "puzzle_id": pid,
                        "predicted_grid": raw_str,
                        "raw_output": raw_str,
                        "latency_ms": 0.0,
                        "error": None,
                    }
                parsed[pid] = entry
        else:
            raise ValueError("JSON predictions file must be a list of objects or a mapping.")

    elif ext == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise ValueError("CSV predictions file is missing a header row.")
        fields = {name.strip() for name in reader.fieldnames if name}
        if not (fields & set(_ID_KEYS)):
            raise ValueError("CSV predictions file must contain a `puzzle_id` or `id` column.")
        if not (fields & set(_PRED_KEYS)):
            raise ValueError(
                "CSV predictions file must contain a `predicted_grid`, "
                "`prediction`, or `grid` column."
            )
        for row in reader:
            cleaned = {k.strip(): v for k, v in row.items() if k is not None}
            if not any(str(v or "").strip() for v in cleaned.values()):
                continue
            pid, entry = _extract_entry(cleaned)
            parsed[pid] = entry

    if not parsed:
        raise ValueError("No prediction records found in file.")
    return parsed


class PredictionsFileAdapter(SudokuModelAdapter):
    """Evaluate precomputed predictions loaded from a `.jsonl`, `.json`, or `.csv` file."""

    adapter_type = "predictions_file"

    def __init__(
        self,
        predictions_by_id: dict[str, dict[str, Any]] | None = None,
        file_path: str | Path | None = None,
        model_name: str | None = None,
    ) -> None:
        if predictions_by_id is not None:
            self.predictions_by_id = dict(predictions_by_id)
            default_name = "Uploaded Predictions"
        elif file_path is not None:
            path = Path(file_path).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"Predictions file not found: {path}")
            self.predictions_by_id = parse_predictions_bytes(path.read_bytes(), path.name)
            default_name = f"File: {path.name}"
        else:
            raise ValueError("PredictionsFileAdapter requires `predictions_by_id` or `file_path`.")

        self.model_name = model_name or default_name

    def solve_one(self, task: BenchmarkTask) -> Prediction:
        entry = self.predictions_by_id.get(task.puzzle_id)
        if entry is None:
            return Prediction(
                puzzle_id=task.puzzle_id,
                predicted_grid=None,
                latency_ms=0.0,
                parse_ok=False,
                error=f"No prediction provided for puzzle_id '{task.puzzle_id}'",
            )

        raw_pred = entry.get("predicted_grid")
        grid = extract_grid_from_text(raw_pred) if isinstance(raw_pred, str) else None
        return Prediction(
            puzzle_id=task.puzzle_id,
            predicted_grid=grid,
            latency_ms=float(entry.get("latency_ms", 0.0)),
            parse_ok=grid is not None,
            raw_output=entry.get("raw_output"),
            error=entry.get("error")
            or (None if grid is not None else "Could not parse 81-char grid from prediction"),
        )
