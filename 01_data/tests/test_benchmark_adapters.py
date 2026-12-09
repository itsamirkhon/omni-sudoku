"""Behavioral tests for benchmark_core parser, metrics, adapters, store, and runner."""

from __future__ import annotations

import json
import random
import sqlite3
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from benchmark_core.adapters import (
    CLISubprocessAdapter,
    ExactBacktrackingAdapter,
    LogicOnlyAdapter,
    OpenAICompatibleLLMAdapter,
    PredictionsFileAdapter,
    PythonScriptAdapter,
    RandomLegalAdapter,
    parse_predictions_bytes,
    sanitize_adapter_config,
)
from benchmark_core.metrics import aggregate_metrics, evaluate_prediction
from benchmark_core.protocol import BenchmarkTask, Prediction, extract_grid_from_text
from benchmark_core.runner import BenchmarkRunner
from benchmark_core.store import RunStore
from rules.prompts import render_rule_prompt
from rules.registry import OOD_RULE_COMBO, rule_ids_to_key
from solver_generator.generator import generate_puzzle
from solver_generator.solver import solve_with_trace


def _make_task(rule_ids: tuple[str, ...], seed: int, puzzle_id: str) -> BenchmarkTask:
    rng = random.Random(seed)
    gen = generate_puzzle(rule_ids, rng)
    rk = rule_ids_to_key(rule_ids)
    return BenchmarkTask(
        puzzle_id=puzzle_id,
        puzzle=gen.puzzle,
        solution=gen.solution,
        rule_ids=tuple(rule_ids),
        rule_key=rk,
        rule_prompt=render_rule_prompt(rule_ids),
        difficulty=gen.difficulty,
        is_ood_rules=(tuple(rule_ids) == tuple(OOD_RULE_COMBO)),
    )


@pytest.fixture(scope="module")
def sample_tasks() -> list[BenchmarkTask]:
    return [
        _make_task(("classic",), seed=101, puzzle_id="p_classic_1"),
        _make_task(("classic", "diagonal"), seed=202, puzzle_id="p_diag_1"),
        _make_task(("classic", "anti_king"), seed=303, puzzle_id="p_king_1"),
        _make_task(OOD_RULE_COMBO, seed=404, puzzle_id="p_ood_1"),
    ]


class _FakeDatasetStore:
    """Minimal DatasetStore stub for testing BenchmarkRunner end-to-end."""

    def __init__(self, tasks: list[BenchmarkTask]) -> None:
        self.db_path = Path("in_memory_dataset.sqlite")
        self._tasks = list(tasks)
        self._by_id = {t.puzzle_id: t for t in tasks}

    def exists(self) -> bool:
        return True

    def get_puzzles_by_ids(self, ids: list[str]) -> dict[str, BenchmarkTask]:
        return {pid: self._by_id[pid] for pid in ids if pid in self._by_id}

    def sample_for_benchmark(
        self,
        *,
        split: str = "test",
        rule_key: str | None = None,
        difficulty: str | None = None,
        is_ood_rules: bool | None = None,
        limit: int = 100,
        stratified: bool = True,
        seed: int = 42,
    ) -> list[BenchmarkTask]:
        items = list(self._tasks)
        if rule_key is not None:
            items = [t for t in items if t.rule_key == rule_key]
        if difficulty is not None:
            items = [t for t in items if t.difficulty == difficulty]
        if is_ood_rules is not None:
            items = [t for t in items if t.is_ood_rules == is_ood_rules]
        if limit and limit > 0:
            items = items[:limit]
        return items


def test_extract_grid_from_text_formats(sample_tasks: list[BenchmarkTask]) -> None:
    task = sample_tasks[0]
    sol = task.solution

    # 1) Plain 81-char string and dots normalization
    assert extract_grid_from_text(sol) == sol
    dotted = task.puzzle.replace("0", ".")
    assert extract_grid_from_text(dotted) == task.puzzle

    # 2) Markdown fenced code blocks: prefers the LAST valid block after CoT
    cot_text = (
        "Let's analyze the input puzzle:\n"
        f"```text\n{task.puzzle}\n```\n"
        "After checking rows, columns, and boxes, the final solution is:\n"
        f"```sudoku\n{sol}\n```\n"
    )
    assert extract_grid_from_text(cot_text) == sol

    # 3) Formatted 9x9 board with pipes and horizontal dividers
    rows: list[str] = []
    for r in range(9):
        row = sol[r * 9 : (r + 1) * 9]
        g1, g2, g3 = " ".join(row[0:3]), " ".join(row[3:6]), " ".join(row[6:9])
        rows.append(f"{g1} | {g2} | {g3}")
        if r in (2, 5):
            rows.append("------+-------+------")
    formatted_board = "Here is the solved grid:\n" + "\n".join(rows)
    assert extract_grid_from_text(formatted_board) == sol

    # 4) Invalid / empty outputs return None
    assert extract_grid_from_text("") is None
    assert extract_grid_from_text(None) is None
    assert extract_grid_from_text("I could not solve this puzzle.") is None


def test_builtin_baselines(sample_tasks: list[BenchmarkTask]) -> None:
    # Exact backtracking solves 100% across classic, variants, and OOD combo
    exact = ExactBacktrackingAdapter()
    exact_items = [evaluate_prediction(t, exact.solve_one(t)) for t in sample_tasks]
    exact_metrics = aggregate_metrics(exact_items)
    assert exact_metrics["overall"]["exact_board_solve_rate"] == 1.0
    assert exact_metrics["overall"]["cell_accuracy"] == 1.0
    assert exact_metrics["overall"]["clue_preservation_rate"] == 1.0
    assert exact_metrics["overall"]["constraint_validity_rate"] == 1.0
    assert exact_metrics["overall"]["avg_conflicts"] == 0.0
    assert exact_metrics["ood_rules"]["exact_board_solve_rate"] == 1.0

    # Logic-only preserves all clues and produces valid 81-char grids
    logic = LogicOnlyAdapter()
    logic_items = [evaluate_prediction(t, logic.solve_one(t)) for t in sample_tasks]
    logic_metrics = aggregate_metrics(logic_items)
    assert logic_metrics["overall"]["parse_success_rate"] == 1.0
    assert logic_metrics["overall"]["clue_preservation_rate"] == 1.0

    # Random legal baseline is deterministic for fixed seed and preserves clues
    rand_a = RandomLegalAdapter(seed=7)
    rand_b = RandomLegalAdapter(seed=7)
    preds_a = [rand_a.solve_one(t) for t in sample_tasks]
    preds_b = [rand_b.solve_one(t) for t in sample_tasks]
    assert [p.predicted_grid for p in preds_a] == [p.predicted_grid for p in preds_b]
    rand_items = [evaluate_prediction(t, p) for t, p in zip(sample_tasks, preds_a, strict=True)]
    rand_metrics = aggregate_metrics(rand_items)
    assert rand_metrics["overall"]["parse_success_rate"] == 1.0
    assert rand_metrics["overall"]["clue_preservation_rate"] == 1.0


def test_cli_subprocess_jsonl_and_plain(tmp_path: Path, sample_tasks: list[BenchmarkTask]) -> None:
    task = sample_tasks[1]  # classic+diagonal
    captured_path = tmp_path / "captured.json"
    cli_script = tmp_path / "mock_cli.py"
    cli_script.write_text(
        f"""
import json, sys
raw = sys.stdin.readline().strip()
if raw.startswith("{{"):
    req = json.loads(raw)
    with open({str(captured_path)!r}, "w", encoding="utf-8") as fh:
        json.dump(req, fh)
    print(json.dumps({{"id": req["id"], "predicted_grid": {task.solution!r}}}))
else:
    print({task.solution!r})
""".strip()
        + "\n",
        encoding="utf-8",
    )

    jsonl_adapter = CLISubprocessAdapter([sys.executable, str(cli_script)], mode="jsonl")
    pred = jsonl_adapter.solve_one(task)
    assert pred.parse_ok is True
    assert pred.predicted_grid == task.solution

    received = json.loads(captured_path.read_text(encoding="utf-8"))
    assert received["id"] == task.puzzle_id
    assert received["puzzle"] == task.puzzle
    assert received["rules"] == list(task.rule_ids)
    assert received["rule_key"] == task.rule_key
    assert "diagonal" in received["rule_prompt"].lower()

    plain_adapter = CLISubprocessAdapter([sys.executable, str(cli_script)], mode="plain")
    plain_pred = plain_adapter.solve_one(task)
    assert plain_pred.parse_ok is True
    assert plain_pred.predicted_grid == task.solution


def test_python_script_adapter_modes(tmp_path: Path, sample_tasks: list[BenchmarkTask]) -> None:
    task = sample_tasks[2]  # classic+anti_king

    # 1) solve(puzzle, rules)
    script_two = tmp_path / "solver_two_args.py"
    script_two.write_text(
        f"""
def solve(puzzle, rules):
    assert "anti_king" in rules
    return {task.solution!r}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    adapter_two = PythonScriptAdapter(script_two)
    pred_two = adapter_two.solve_one(task)
    assert pred_two.parse_ok is True
    assert pred_two.predicted_grid == task.solution

    # 2) solve(puzzle)
    script_one = tmp_path / "solver_one_arg.py"
    script_one.write_text(
        f"""
def solve(puzzle):
    return {task.solution!r}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    adapter_one = PythonScriptAdapter(script_one)
    pred_one = adapter_one.solve_one(task)
    assert pred_one.parse_ok is True
    assert pred_one.predicted_grid == task.solution

    # 3) solve_batch(tasks)
    script_batch = tmp_path / "solver_batch.py"
    script_batch.write_text(
        f"""
def solve_batch(tasks):
    return [{task.solution!r} for _ in tasks]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    adapter_batch = PythonScriptAdapter(script_batch)
    preds = adapter_batch.solve_batch([task])
    assert len(preds) == 1
    assert preds[0].predicted_grid == task.solution


def test_openai_compatible_llm_sends_rule_prompt_and_redacts_api_key(
    tmp_path: Path,
    sample_tasks: list[BenchmarkTask],
) -> None:
    task = sample_tasks[3]  # OOD: classic+diagonal+anti_king
    secret_key = "sk-super-secret-do-not-persist-9999"
    captured_requests: list[dict[str, Any]] = []
    captured_auth: list[str | None] = []

    class _MockLLMHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)
            captured_auth.append(self.headers.get("Authorization"))

            response_payload = {
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"Reasoning step by step...\n```text\n{task.solution}\n```",
                        },
                    }
                ],
            }
            encoded = json.dumps(response_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        db_path = tmp_path / "runs.sqlite"
        run_store = RunStore(db_path)
        runner = BenchmarkRunner(_FakeDatasetStore([task]), run_store)

        cfg = {
            "base_url": f"http://127.0.0.1:{port}/v1",
            "model": "mock-sudoku-llm",
            "api_key": secret_key,
            "prompt_style": "cot",
            "concurrency": 2,
        }
        run = runner.run_sync(
            adapter_type="openai_compatible_llm",
            adapter_config=cfg,
            model_name="Mock LLM",
            split="test",
            limit=1,
        )

        assert run["status"] == "completed"
        assert run["metrics"]["overall"]["exact_board_solve_rate"] == 1.0
        assert run["adapter_config"]["api_key"] == "***"
        assert captured_auth == [f"Bearer {secret_key}"]

        # Verify the rule prompt for OOD rules was included in the LLM messages
        assert len(captured_requests) == 1
        sent_messages = captured_requests[0]["messages"]
        combined_prompt = "\n".join(m["content"] for m in sent_messages).lower()
        assert "diagonal" in combined_prompt
        assert "king" in combined_prompt

        # Verify raw secret NEVER appears anywhere in the persisted SQLite DB
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute("SELECT adapter_config_json FROM eval_runs").fetchall()
            raw_configs = [row[0] for row in rows]
        assert all(secret_key not in blob for blob in raw_configs)
        assert sanitize_adapter_config({"api_key": secret_key, "nested": {"token": "abc"}}) == {
            "api_key": "***",
            "nested": {"token": "***"},
        }

        # Also verify direct OpenAICompatibleLLMAdapter batch execution
        with OpenAICompatibleLLMAdapter(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="mock-sudoku-llm",
            api_key=secret_key,
            prompt_style="standard",
            concurrency=2,
        ) as direct_llm:
            batch_preds = direct_llm.solve_batch([task, task])
        assert len(batch_preds) == 2
        assert all(p.parse_ok and p.predicted_grid == task.solution for p in batch_preds)

        # Verify cascade delete removes predictions too
        preds, total = run_store.query_predictions(run["run_id"])
        assert total == 1
        assert len(preds) == 1
        assert run_store.delete_run(run["run_id"]) is True
        _, after_total = run_store.query_predictions(run["run_id"])
        assert after_total == 0
    finally:
        server.shutdown()
        server.server_close()


def test_predictions_file_clue_violation_and_formats(sample_tasks: list[BenchmarkTask]) -> None:
    task_ok = sample_tasks[0]
    task_bad = sample_tasks[1]

    # Corrupt the very first non-zero clue in task_bad's solution
    clue_idx = next(idx for idx, ch in enumerate(task_bad.puzzle) if ch != "0")
    original_clue = task_bad.puzzle[clue_idx]
    corrupted_digit = "1" if original_clue != "1" else "2"
    corrupted_grid = (
        task_bad.solution[:clue_idx] + corrupted_digit + task_bad.solution[clue_idx + 1 :]
    )

    # 1) JSONL bytes parsing + evaluation detects clue violation
    jsonl_bytes = (
        json.dumps({"puzzle_id": task_ok.puzzle_id, "predicted_grid": task_ok.solution})
        + "\n"
        + json.dumps({"puzzle_id": task_bad.puzzle_id, "predicted_grid": corrupted_grid})
        + "\n"
    ).encode("utf-8")
    parsed_jsonl = parse_predictions_bytes(jsonl_bytes, "preds.jsonl")
    adapter = PredictionsFileAdapter(predictions_by_id=parsed_jsonl)

    eval_ok = evaluate_prediction(task_ok, adapter.solve_one(task_ok))
    eval_bad = evaluate_prediction(task_bad, adapter.solve_one(task_bad))

    assert eval_ok.exact_match is True
    assert eval_ok.clues_preserved is True
    assert eval_ok.constraint_valid is True

    assert eval_bad.parse_ok is True
    assert eval_bad.clues_preserved is False
    assert clue_idx in eval_bad.clue_violation_indices
    assert eval_bad.constraint_valid is False
    assert eval_bad.exact_match is False

    summary = aggregate_metrics([eval_ok, eval_bad])
    assert summary["overall"]["clue_preservation_rate"] == 0.5
    assert summary["overall"]["exact_board_solve_rate"] == 0.5

    # 2) CSV and JSON formats also parse cleanly
    csv_bytes = (
        f"puzzle_id,predicted_grid,latency_ms\n{task_ok.puzzle_id},{task_ok.solution},12.5\n"
    ).encode()
    parsed_csv = parse_predictions_bytes(csv_bytes, "preds.csv")
    assert parsed_csv[task_ok.puzzle_id]["predicted_grid"] == task_ok.solution
    assert parsed_csv[task_ok.puzzle_id]["latency_ms"] == 12.5

    json_bytes = json.dumps({task_ok.puzzle_id: task_ok.solution}).encode()
    parsed_json = parse_predictions_bytes(json_bytes, "preds.json")
    assert parsed_json[task_ok.puzzle_id]["predicted_grid"] == task_ok.solution

    # 3) raw_output-only JSONL record parses cleanly
    raw_only_bytes = (
        json.dumps({"puzzle_id": task_ok.puzzle_id, "raw_output": f"```\n{task_ok.solution}\n```"})
        + "\n"
    ).encode()
    parsed_raw_only = parse_predictions_bytes(raw_only_bytes, "raw_only.jsonl")
    raw_adapter = PredictionsFileAdapter(predictions_by_id=parsed_raw_only)
    assert raw_adapter.solve_one(task_ok).predicted_grid == task_ok.solution


def test_direct_adapter_error_handling_and_solve_with_trace_sanity(
    sample_tasks: list[BenchmarkTask],
) -> None:
    task = sample_tasks[0]
    res = solve_with_trace(task.puzzle, task.rule_ids, count_limit=1)
    assert res.solved is True
    assert res.solution == task.solution

    # Unparseable prediction produces zeroed metrics without crashing
    bad_pred = Prediction(
        puzzle_id=task.puzzle_id,
        predicted_grid="not-a-grid",
        latency_ms=3.0,
        parse_ok=False,
        error="parse failure",
    )
    evaluated = evaluate_prediction(task, bad_pred)
    assert evaluated.parse_ok is False
    assert evaluated.clues_preserved is False
    assert evaluated.constraint_valid is False
    assert evaluated.cell_accuracy == 0.0
