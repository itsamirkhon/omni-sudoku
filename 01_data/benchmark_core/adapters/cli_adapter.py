"""External CLI subprocess adapter supporting JSONL and plain 81-char protocols."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from collections.abc import Sequence

from benchmark_core.protocol import (
    BenchmarkTask,
    Prediction,
    SudokuModelAdapter,
    extract_grid_from_text,
)


def _extract_from_cli_stdout(stdout: str, mode: str) -> str | None:
    stripped = stdout.strip()
    if not stripped:
        return None
    if mode == "jsonl":
        # Try parsing last non-empty line as JSON first, then full output
        for candidate_line in reversed(stripped.splitlines()):
            line = candidate_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                for key in ("predicted_grid", "prediction", "solution", "grid", "output"):
                    val = obj.get(key)
                    if isinstance(val, str):
                        grid = extract_grid_from_text(val)
                        if grid is not None:
                            return grid
            elif isinstance(obj, str):
                grid = extract_grid_from_text(obj)
                if grid is not None:
                    return grid
    return extract_grid_from_text(stripped)


class CLISubprocessAdapter(SudokuModelAdapter):
    """Run an external CLI command per puzzle via stdin/stdout (no shell=True)."""

    adapter_type = "cli_subprocess"

    def __init__(
        self,
        command: str | Sequence[str],
        mode: str = "jsonl",
        timeout_s: float = 30.0,
        cwd: str | None = None,
        model_name: str | None = None,
    ) -> None:
        if isinstance(command, str):
            args = shlex.split(command.strip())
        else:
            args = [str(part) for part in command if str(part)]
        if not args:
            raise ValueError("CLISubprocessAdapter requires a non-empty command.")
        if mode not in ("jsonl", "plain"):
            raise ValueError(f"Unsupported CLI mode '{mode}'; expected 'jsonl' or 'plain'.")
        if float(timeout_s) <= 0:
            raise ValueError("timeout_s must be positive.")

        self.args = args
        self.mode = mode
        self.timeout_s = float(timeout_s)
        self.cwd = cwd or None
        self.model_name = model_name or f"CLI: {args[0]}"

    def solve_one(self, task: BenchmarkTask) -> Prediction:
        if self.mode == "jsonl":
            payload = (
                json.dumps(
                    {
                        "id": task.puzzle_id,
                        "puzzle": task.puzzle,
                        "rules": list(task.rule_ids),
                        "rule_key": task.rule_key,
                        "rule_prompt": task.rule_prompt,
                    }
                )
                + "\n"
            )
        else:
            payload = f"{task.puzzle}\n"

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                self.args,
                input=payload,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                cwd=self.cwd,
                check=False,
            )
        except subprocess.TimeoutExpired:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return Prediction(
                puzzle_id=task.puzzle_id,
                predicted_grid=None,
                latency_ms=latency_ms,
                parse_ok=False,
                error=f"CLI command timed out after {self.timeout_s}s",
            )
        except OSError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return Prediction(
                puzzle_id=task.puzzle_id,
                predicted_grid=None,
                latency_ms=latency_ms,
                parse_ok=False,
                error=f"Failed to execute CLI command: {exc}",
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_output = proc.stdout or ""
        if proc.returncode != 0:
            stderr_preview = (proc.stderr or "").strip()[:400]
            return Prediction(
                puzzle_id=task.puzzle_id,
                predicted_grid=None,
                latency_ms=latency_ms,
                parse_ok=False,
                raw_output=raw_output or None,
                error=f"CLI exited with status {proc.returncode}: {stderr_preview}",
            )

        grid = _extract_from_cli_stdout(raw_output, self.mode)
        return Prediction(
            puzzle_id=task.puzzle_id,
            predicted_grid=grid,
            latency_ms=latency_ms,
            parse_ok=grid is not None,
            raw_output=raw_output,
            error=None if grid is not None else "Could not parse 81-char grid from CLI output",
        )
