"""CLI entrypoint (`sudoku-eval`) for running rule-aware Sudoku benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dataset_pipeline.storage import DatasetStore, default_artifacts_dir

from benchmark_core.adapters import ADAPTER_SCHEMAS
from benchmark_core.runner import BenchmarkRunner
from benchmark_core.store import RunStore


def _build_parser() -> argparse.ArgumentParser:
    adapter_choices = [schema["type"] for schema in ADAPTER_SCHEMAS]
    parser = argparse.ArgumentParser(
        prog="sudoku-eval",
        description="Evaluate rule-aware Sudoku baselines and external models.",
    )
    parser.add_argument(
        "--adapter",
        required=True,
        choices=adapter_choices,
        help="Model adapter type to benchmark.",
    )
    parser.add_argument("--model-name", default=None, help="Display name for the leaderboard.")
    parser.add_argument(
        "--config",
        default=None,
        help="JSON object string of adapter-specific configuration.",
    )
    parser.add_argument(
        "--config-file",
        default=None,
        help="Path to a JSON file containing adapter-specific configuration.",
    )

    # Convenience flags merged into adapter_config
    parser.add_argument("--command", default=None, help="Command for cli_subprocess adapter.")
    parser.add_argument("--mode", default=None, choices=("jsonl", "plain"), help="CLI I/O mode.")
    parser.add_argument("--script", default=None, help="Python file path for python_script.")
    parser.add_argument("--callable", default=None, help="Callable name inside python_script.")
    parser.add_argument("--predictions-file", default=None, help="File path for predictions_file.")
    parser.add_argument("--base-url", default=None, help="Base URL for openai_compatible_llm.")
    parser.add_argument("--model", default=None, help="Model ID for openai_compatible_llm.")
    parser.add_argument("--api-key", default=None, help="API key for openai_compatible_llm.")
    parser.add_argument(
        "--prompt-style",
        default=None,
        choices=("standard", "cot", "compact"),
        help="Prompt style for openai_compatible_llm.",
    )
    parser.add_argument("--concurrency", type=int, default=None, help="Concurrent LLM requests.")
    parser.add_argument("--timeout", type=float, default=None, help="Per-request timeout seconds.")
    parser.add_argument("--seed", type=int, default=None, help="Adapter RNG seed (random_legal).")

    # Dataset selection
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--rule-key", default=None, help="Filter to a single rule_key.")
    parser.add_argument("--difficulty", default=None, help="Filter to a single difficulty tier.")
    ood_group = parser.add_mutually_exclusive_group()
    ood_group.add_argument("--ood-only", action="store_true", help="Evaluate OOD rule combos only.")
    ood_group.add_argument(
        "--in-dist-only", action="store_true", help="Evaluate in-distribution rules only."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max puzzles to evaluate (0 evaluates all matching puzzles in split).",
    )
    parser.add_argument(
        "--no-stratified",
        action="store_true",
        help="Disable stratified sampling across rules and difficulties.",
    )
    parser.add_argument("--dataset-seed", type=int, default=42, help="Sampling RNG seed.")
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation batch size.")
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Artifacts directory containing dataset.sqlite and runs.sqlite.",
    )
    parser.add_argument("--json", action="store_true", help="Print full JSON run summary.")
    return parser


def _load_adapter_config(args: argparse.Namespace) -> dict[str, Any]:
    config: dict[str, Any] = {}
    if args.config_file:
        raw_text = Path(args.config_file).expanduser().read_text(encoding="utf-8")
        loaded = json.loads(raw_text)
        if not isinstance(loaded, dict):
            raise ValueError("--config-file must contain a JSON object.")
        config.update(loaded)
    if args.config:
        loaded = json.loads(args.config)
        if not isinstance(loaded, dict):
            raise ValueError("--config must be a JSON object string.")
        config.update(loaded)

    overrides = {
        "command": args.command,
        "mode": args.mode,
        "script_path": args.script,
        "callable_name": args.callable,
        "file_path": args.predictions_file,
        "base_url": args.base_url,
        "model": args.model,
        "api_key": args.api_key,
        "prompt_style": args.prompt_style,
        "concurrency": args.concurrency,
        "timeout_s": args.timeout,
        "seed": args.seed,
    }
    for key, val in overrides.items():
        if val is not None:
            config[key] = val
    return config


def _format_pct(value: float) -> str:
    return f"{value * 100.0:6.2f}%"


def _print_summary(run: dict[str, Any]) -> None:
    metrics = run.get("metrics") or {}
    overall = metrics.get("overall") or {}
    print(f"Run ID:     {run['run_id']}")
    print(f"Model:      {run['model_name']} ({run['adapter_type']})")
    print(
        f"Split:      {run['split']} | Status: {run['status']} "
        f"({run['completed_tasks']}/{run['total_tasks']})"
    )
    if run.get("error"):
        print(f"Error:      {run['error']}")
    if not overall:
        return

    print(
        f"Overall:    solve={_format_pct(overall['exact_board_solve_rate'])}  "
        f"cell_acc={_format_pct(overall['cell_accuracy'])}  "
        f"clues={_format_pct(overall['clue_preservation_rate'])}  "
        f"valid={_format_pct(overall['constraint_validity_rate'])}  "
        f"parse={_format_pct(overall['parse_success_rate'])}  "
        f"p50={overall['latency_ms_p50']:.2f}ms"
    )

    by_rule = metrics.get("by_rule") or {}
    if by_rule:
        print("\nBy Rule:")
        for rk, stats in by_rule.items():
            print(
                f"  {rk:<30s} n={stats['count']:<4d} "
                f"solve={_format_pct(stats['exact_board_solve_rate'])} "
                f"cell={_format_pct(stats['cell_accuracy'])} "
                f"valid={_format_pct(stats['constraint_validity_rate'])}"
            )

    by_diff = metrics.get("by_difficulty") or {}
    if by_diff:
        print("\nBy Difficulty:")
        for diff, stats in by_diff.items():
            print(
                f"  {diff:<12s} n={stats['count']:<4d} "
                f"solve={_format_pct(stats['exact_board_solve_rate'])} "
                f"cell={_format_pct(stats['cell_accuracy'])} "
                f"valid={_format_pct(stats['constraint_validity_rate'])}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `sudoku-eval`."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        adapter_config = _load_adapter_config(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error loading adapter configuration: {exc}", file=sys.stderr)
        return 2

    artifacts_dir = (
        Path(args.artifacts_dir).expanduser().resolve()
        if args.artifacts_dir
        else default_artifacts_dir()
    )
    dataset_store = DatasetStore(artifacts_dir / "dataset.sqlite")
    run_store = RunStore(artifacts_dir / "runs.sqlite")
    runner = BenchmarkRunner(dataset_store, run_store)

    is_ood: bool | None = None
    if args.ood_only:
        is_ood = True
    elif args.in_dist_only:
        is_ood = False

    try:
        run = runner.run_sync(
            adapter_type=args.adapter,
            adapter_config=adapter_config,
            model_name=args.model_name,
            split=args.split,
            rule_key=args.rule_key,
            difficulty=args.difficulty,
            is_ood_rules=is_ood,
            limit=args.limit,
            stratified=not args.no_stratified,
            seed=args.dataset_seed,
            batch_size=args.batch_size,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(run, indent=2))
    else:
        _print_summary(run)

    return 0 if run.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
