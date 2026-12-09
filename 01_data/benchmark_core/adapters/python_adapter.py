"""Custom Python script adapter supporting solve(puzzle, rules), solve(puzzle), solve_batch."""

from __future__ import annotations

import importlib.util
import inspect
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from benchmark_core.protocol import (
    BenchmarkTask,
    Prediction,
    SudokuModelAdapter,
    extract_grid_from_text,
)


def _coerce_prediction(task: BenchmarkTask, result: Any, latency_ms: float) -> Prediction:
    if isinstance(result, Prediction):
        return result
    if isinstance(result, dict):
        raw_text = None
        for key in ("predicted_grid", "prediction", "solution", "grid", "output"):
            val = result.get(key)
            if isinstance(val, str):
                raw_text = val
                break
        grid = extract_grid_from_text(raw_text)
        return Prediction(
            puzzle_id=task.puzzle_id,
            predicted_grid=grid,
            latency_ms=float(result.get("latency_ms", latency_ms)),
            parse_ok=grid is not None,
            raw_output=str(result.get("raw_output", raw_text or "")),
            error=result.get("error") or (None if grid is not None else "Unparseable dict output"),
        )
    if isinstance(result, str):
        grid = extract_grid_from_text(result)
        return Prediction(
            puzzle_id=task.puzzle_id,
            predicted_grid=grid,
            latency_ms=latency_ms,
            parse_ok=grid is not None,
            raw_output=result,
            error=None if grid is not None else "Could not parse 81-char grid from script output",
        )
    return Prediction(
        puzzle_id=task.puzzle_id,
        predicted_grid=None,
        latency_ms=latency_ms,
        parse_ok=False,
        raw_output=repr(result),
        error=f"Unsupported return type from Python script: {type(result).__name__}",
    )


def _accepts_two_positional_args(fn: Callable[..., Any]) -> bool:
    sig = inspect.signature(fn)
    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= 2


class PythonScriptAdapter(SudokuModelAdapter):
    """Load a Python file exposing `solve(puzzle, rules)`, `solve(puzzle)`, or `solve_batch`."""

    adapter_type = "python_script"

    def __init__(
        self,
        script_path: str | Path,
        callable_name: str | None = None,
        model_name: str | None = None,
    ) -> None:
        path = Path(script_path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Python script not found: {path}")

        module_name = f"_sudoku_user_adapter_{abs(hash(str(path)))}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load Python module from: {path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.script_path = path
        self._module = module
        self._solve_fn: Callable[..., Any] | None = None
        self._solve_batch_fn: Callable[..., Any] | None = None

        if callable_name:
            fn = getattr(module, callable_name, None)
            if not callable(fn):
                raise ValueError(f"Callable '{callable_name}' not found in {path}")
            if callable_name == "solve_batch":
                self._solve_batch_fn = fn
            else:
                self._solve_fn = fn
        else:
            batch_fn = getattr(module, "solve_batch", None)
            single_fn = getattr(module, "solve", None)
            if callable(batch_fn):
                self._solve_batch_fn = batch_fn
            if callable(single_fn):
                self._solve_fn = single_fn

        if self._solve_fn is None and self._solve_batch_fn is None:
            raise ValueError(
                f"Script {path} must define a callable `solve(puzzle, rules)`, "
                "`solve(puzzle)`, or `solve_batch(tasks)`."
            )

        self._pass_rules = (
            _accepts_two_positional_args(self._solve_fn) if self._solve_fn is not None else False
        )
        self.model_name = model_name or f"Python: {path.name}"

    def solve_one(self, task: BenchmarkTask) -> Prediction:
        if self._solve_fn is None:
            return self.solve_batch([task])[0]

        t0 = time.perf_counter()
        try:
            if self._pass_rules:
                raw = self._solve_fn(task.puzzle, list(task.rule_ids))
            else:
                raw = self._solve_fn(task.puzzle)
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return Prediction(
                puzzle_id=task.puzzle_id,
                predicted_grid=None,
                latency_ms=latency_ms,
                parse_ok=False,
                error=f"Python script raised {type(exc).__name__}: {exc}",
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return _coerce_prediction(task, raw, latency_ms)

    def solve_batch(self, tasks: Sequence[BenchmarkTask]) -> list[Prediction]:
        if self._solve_batch_fn is None:
            return [self.solve_one(task) for task in tasks]

        payload = [
            {
                "id": task.puzzle_id,
                "puzzle_id": task.puzzle_id,
                "puzzle": task.puzzle,
                "rules": list(task.rule_ids),
                "rule_ids": list(task.rule_ids),
                "rule_key": task.rule_key,
                "rule_prompt": task.rule_prompt,
                "difficulty": task.difficulty,
            }
            for task in tasks
        ]
        t0 = time.perf_counter()
        try:
            results = self._solve_batch_fn(payload)
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return [
                Prediction(
                    puzzle_id=task.puzzle_id,
                    predicted_grid=None,
                    latency_ms=latency_ms / max(len(tasks), 1),
                    parse_ok=False,
                    error=f"solve_batch raised {type(exc).__name__}: {exc}",
                )
                for task in tasks
            ]

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / max(len(tasks), 1)
        if not isinstance(results, Sequence) or len(results) != len(tasks):
            return [
                Prediction(
                    puzzle_id=task.puzzle_id,
                    predicted_grid=None,
                    latency_ms=per_item_ms,
                    parse_ok=False,
                    error="solve_batch must return a sequence matching the number of input tasks",
                )
                for task in tasks
            ]
        return [
            _coerce_prediction(task, item, per_item_ms)
            for task, item in zip(tasks, results, strict=True)
        ]
