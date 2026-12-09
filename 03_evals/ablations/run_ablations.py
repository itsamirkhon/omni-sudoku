"""Reproducible Stage 3 ablation suite for rule-conditioned Sudoku diffusion models.

Experiments:
  1. Model Comparison: Masked-DiT vs Continuous-DDPM across all 5 ID rule families,
     OOD (`classic+diagonal+anti_king`), and all 4 difficulty tiers.
  2. Steps vs Accuracy Curve: `steps in [1, 2, 4, 8, 16, 32, 64]` for both models.
  3. Unmasking Strategy & Guidance Ablation (Masked-DiT):
     `random`, `confidence`, `entropy`, `margin`, and `margin + constraint_guidance`.

Reuses Stage 1 `benchmark_core.metrics` and `dataset_pipeline.storage` directly with
zero duplicate metric logic, and generates clean JSON, Markdown, and zero-dependency SVG charts.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmark_core.metrics import aggregate_metrics, evaluate_prediction
from benchmark_core.protocol import BenchmarkTask, Prediction, extract_grid_from_text
from dataset_pipeline.storage import DatasetStore
from export_sdif.format_spec import HEADER_SIZE, SdifHeader

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from svg_charts import PALETTE, render_dual_line_svg, render_grouped_bar_svg  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLI_BIN = REPO_ROOT / "04_inference_cpp" / "build" / "sudoku-cli"
DEFAULT_DATA_DIR = REPO_ROOT / "01_data" / "artifacts"
DEFAULT_OUT_DIR = REPO_ROOT / "03_evals" / "reports"
EXPORTS_DIR = REPO_ROOT / "02_training" / "artifacts" / "exports"
SMOKE_DIR = REPO_ROOT / "02_training" / "artifacts"

STRATEGY_CONFIGS: tuple[tuple[str, str, bool], ...] = (
    ("random", "random", False),
    ("confidence", "confidence", False),
    ("entropy", "entropy", False),
    ("margin", "margin", False),
    ("margin+guidance", "margin", True),
)

RULE_SHORT_LABELS: dict[str, str] = {
    "classic": "Classic",
    "classic+anti_king": "Anti-King",
    "classic+anti_knight": "Anti-Knight",
    "classic+diagonal": "Diagonal",
    "classic+hyper": "Hyper",
    "classic+diagonal+anti_king": "Diag+King\n(OOD)",
}


def _resolve_model_path(explicit: Path | None, model_kind: str) -> tuple[Path, str]:
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Requested {model_kind} .sdif not found: {resolved}")
        return resolved, "custom"

    export_name = "masked_dit.sdif" if model_kind == "masked" else "continuous_ddpm.sdif"
    exported = EXPORTS_DIR / export_name
    if exported.is_file():
        return exported, "trained_export"

    smoke = SMOKE_DIR / f"smoke_{model_kind}" / "best.sdif"
    if smoke.is_file():
        return smoke, "smoke"

    raise FileNotFoundError(
        f"No .sdif model found for {model_kind}. Checked {exported} and {smoke}."
    )


def _read_sdif_metadata(sdif_path: Path) -> dict[str, Any]:
    with sdif_path.open("rb") as fh:
        raw = fh.read(HEADER_SIZE)
    header = SdifHeader.unpack(raw)
    cfg = header.to_config()
    return {
        "path": str(sdif_path),
        "file_size_bytes": sdif_path.stat().st_size,
        "model_type": cfg.model_type,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "d_ff": cfg.d_ff,
        "num_tensors": header.num_tensors,
    }


@contextlib.contextmanager
def _scoped_env(updates: dict[str, str]) -> Iterator[None]:
    prev = {k: os.environ.get(k) for k in updates}
    try:
        os.environ.update(updates)
        yield
    finally:
        for k, old in prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _solve_with_cpp_cli(
    cli_bin: Path,
    model_path: Path,
    model_type: str,
    tasks: Sequence[BenchmarkTask],
    *,
    steps: int,
    strategy: str,
    guidance: bool,
    seed: int,
) -> list[Prediction]:
    cmd = [
        str(cli_bin),
        "--mode",
        "batch",
        "--model",
        str(model_path),
        "--steps",
        str(steps),
        "--seed",
        str(seed),
    ]
    if model_type == "masked":
        cmd.extend(["--strategy", strategy, "--guidance", "1" if guidance else "0"])

    stdin_lines = [
        json.dumps(
            {
                "id": task.puzzle_id,
                "puzzle": task.puzzle,
                "rules": list(task.rule_ids),
            }
        )
        for task in tasks
    ]
    payload = "\n".join(stdin_lines) + "\n"

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        input=payload,
        capture_output=True,
        text=True,
        timeout=max(120.0, len(tasks) * 15.0),
        check=False,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"sudoku-cli --mode batch failed (exit {proc.returncode}) for {model_path.name}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )

    fallback_ms = wall_ms / max(1, len(tasks))
    by_id: dict[str, dict[str, Any]] = {}
    ordered_objs: list[dict[str, Any]] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            ordered_objs.append(obj)
            pid = obj.get("id")
            if pid is not None:
                by_id[str(pid)] = obj

    preds: list[Prediction] = []
    for idx, task in enumerate(tasks):
        obj = by_id.get(task.puzzle_id)
        if obj is None and idx < len(ordered_objs):
            obj = ordered_objs[idx]

        if obj is None:
            preds.append(
                Prediction(
                    puzzle_id=task.puzzle_id,
                    predicted_grid=None,
                    latency_ms=fallback_ms,
                    parse_ok=False,
                    error="Missing JSONL output line from sudoku-cli",
                )
            )
            continue

        grid: str | None = None
        for key in ("solution", "predicted_grid", "prediction", "grid", "output"):
            val = obj.get(key)
            if isinstance(val, str):
                grid = extract_grid_from_text(val)
                if grid is not None:
                    break

        lat = obj.get("latency_ms")
        latency_ms = float(lat) if isinstance(lat, int | float) and lat > 0 else fallback_ms
        preds.append(
            Prediction(
                puzzle_id=task.puzzle_id,
                predicted_grid=grid,
                latency_ms=latency_ms,
                parse_ok=grid is not None,
                error=None if grid is not None else "Unparseable grid from sudoku-cli",
            )
        )
    return preds


def _solve_with_python_bridge(
    model_path: Path,
    tasks: Sequence[BenchmarkTask],
    *,
    steps: int,
    strategy: str,
    guidance: bool,
    seed: int,
    batch_size: int = 32,
) -> list[Prediction]:
    from train_runner import benchmark_bridge

    env_updates = {
        "SDIF_MODEL_PATH": str(model_path),
        "DIFFUSION_STEPS": str(steps),
        "MASKED_STRATEGY": strategy,
        "CONSTRAINT_GUIDANCE": "1" if guidance else "0",
        "DIFFUSION_SEED": str(seed),
    }

    preds: list[Prediction] = []
    with _scoped_env(env_updates):
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start : start + batch_size]
            payload = [
                {
                    "id": task.puzzle_id,
                    "puzzle": task.puzzle,
                    "rules": list(task.rule_ids),
                    "rule_key": task.rule_key,
                }
                for task in batch
            ]
            t0 = time.perf_counter()
            outputs = benchmark_bridge.solve_batch(payload)
            per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(batch))
            for task, raw_out in zip(batch, outputs, strict=True):
                grid = extract_grid_from_text(raw_out)
                preds.append(
                    Prediction(
                        puzzle_id=task.puzzle_id,
                        predicted_grid=grid,
                        latency_ms=per_item_ms,
                        parse_ok=grid is not None,
                        error=None if grid is not None else "Unparseable grid from python bridge",
                    )
                )
    return preds


def evaluate_configuration(
    *,
    engine: str,
    cli_bin: Path,
    model_path: Path,
    model_type: str,
    tasks: Sequence[BenchmarkTask],
    steps: int,
    strategy: str = "margin",
    guidance: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one inference configuration and compute official Stage 1 aggregated metrics."""
    t0 = time.perf_counter()
    if engine == "cpp":
        preds = _solve_with_cpp_cli(
            cli_bin,
            model_path,
            model_type,
            tasks,
            steps=steps,
            strategy=strategy,
            guidance=guidance,
            seed=seed,
        )
    else:
        preds = _solve_with_python_bridge(
            model_path,
            tasks,
            steps=steps,
            strategy=strategy,
            guidance=guidance,
            seed=seed,
        )
    wall_s = time.perf_counter() - t0
    evaluated = [
        evaluate_prediction(task, pred) for task, pred in zip(tasks, preds, strict=True)
    ]
    metrics = aggregate_metrics(evaluated)
    metrics["wall_seconds"] = round(wall_s, 3)
    return metrics


def _pct(val: float) -> float:
    return round(float(val) * 100.0, 2)


def _format_markdown_report(summary: dict[str, Any]) -> str:
    meta = summary["metadata"]
    exp1 = summary["experiment_1_model_comparison"]
    exp2 = summary["experiment_2_steps_curve"]
    exp3 = summary["experiment_3_strategy_ablation"]

    masked_m = exp1["masked_dit"]
    cont_m = exp1["continuous_ddpm"]
    masked_cfg = meta["models"]["masked_dit"]
    cont_cfg = meta["models"]["continuous_ddpm"]

    lines: list[str] = [
        "# Stage 3 Diffusion-Sudoku Evaluation & Ablation Report",
        "",
        "## Run Configuration",
        "",
        f"- **Timestamp (UTC):** `{meta['created_at']}`",
        f"- **Inference Engine:** `{meta['engine']}`",
        f"- **Test Subset:** `{meta['num_puzzles']}` stratified test puzzles "
        f"(split=`{meta['split']}`, seed=`{meta['seed']}`)",
        f"- **Masked-DiT:** `{masked_cfg['source']}` "
        f"(`d_model={masked_cfg['d_model']}`, `n_layers={masked_cfg['n_layers']}`, "
        f"`n_heads={masked_cfg['n_heads']}`, `{masked_cfg['file_size_bytes'] / 1e6:.2f} MB`)",
        f"- **Continuous-DDPM:** `{cont_cfg['source']}` "
        f"(`d_model={cont_cfg['d_model']}`, `n_layers={cont_cfg['n_layers']}`, "
        f"`n_heads={cont_cfg['n_heads']}`, `{cont_cfg['file_size_bytes'] / 1e6:.2f} MB`)",
        "",
        "---",
        "",
        f"## Experiment 1 — Model Comparison (Masked-DiT vs Continuous-DDPM, "
        f"steps={meta['default_steps']})",
        "",
        "### Overall, In-Distribution & OOD Summary",
        "",
        "| Model | Subset | Count | Exact Solve (%) | Cell Acc (%) | "
        "Constraint Valid (%) | Clues Preserved (%) | Avg Conflicts | Mean Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for label, metrics in (("Masked-DiT", masked_m), ("Continuous-DDPM", cont_m)):
        for sub_key, sub_name in (
            ("overall", "Overall"),
            ("in_distribution", "In-Distribution (5 rules)"),
            ("ood_rules", "OOD (`classic+diagonal+anti_king`)"),
        ):
            g = metrics[sub_key]
            lines.append(
                f"| {label} | {sub_name} | {g['count']} | {_pct(g['exact_board_solve_rate']):.2f} "
                f"| {_pct(g['cell_accuracy']):.2f} | {_pct(g['constraint_validity_rate']):.2f} "
                f"| {_pct(g['clue_preservation_rate']):.2f} | {g['avg_conflicts']:.2f} "
                f"| {g['latency_ms_mean']:.2f} |"
            )

    lines.extend(
        [
            "",
            "### Breakdown by Rule Family (5 ID + OOD)",
            "",
            "| Rule Family | Count | Masked Solve (%) | Masked Cell Acc (%) | "
            "Cont. Solve (%) | Cont. Cell Acc (%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    rule_keys = list(masked_m["by_rule"].keys())
    for rk in rule_keys:
        mg = masked_m["by_rule"][rk]
        cg = cont_m["by_rule"][rk]
        ood_tag = " *(OOD)*" if rk == "classic+diagonal+anti_king" else ""
        lines.append(
            f"| `{rk}`{ood_tag} | {mg['count']} | {_pct(mg['exact_board_solve_rate']):.2f} "
            f"| {_pct(mg['cell_accuracy']):.2f} | {_pct(cg['exact_board_solve_rate']):.2f} "
            f"| {_pct(cg['cell_accuracy']):.2f} |"
        )

    lines.extend(
        [
            "",
            "### Breakdown by Difficulty Tier",
            "",
            "| Difficulty | Count | Masked Solve (%) | Masked Cell Acc (%) | "
            "Cont. Solve (%) | Cont. Cell Acc (%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for diff in masked_m["by_difficulty"]:
        mg = masked_m["by_difficulty"][diff]
        cg = cont_m["by_difficulty"][diff]
        lines.append(
            f"| `{diff}` | {mg['count']} | {_pct(mg['exact_board_solve_rate']):.2f} "
            f"| {_pct(mg['cell_accuracy']):.2f} | {_pct(cg['exact_board_solve_rate']):.2f} "
            f"| {_pct(cg['cell_accuracy']):.2f} |"
        )

    lines.extend(
        [
            "",
            "![Model Comparison by Rule Family](model_comparison_by_rule.svg)",
            "",
            "---",
            "",
            "## Experiment 2 — Sampling Steps vs Accuracy Curve",
            "",
            "| Steps | Masked Solve (%) | Masked Cell Acc (%) | Masked Latency (ms) | "
            "Cont. Solve (%) | Cont. Cell Acc (%) | Cont. Latency (ms) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in exp2["curve"]:
        mg = row["masked_dit"]
        cg = row["continuous_ddpm"]
        lines.append(
            f"| {row['steps']} | {_pct(mg['exact_board_solve_rate']):.2f} "
            f"| {_pct(mg['cell_accuracy']):.2f} | {mg['latency_ms_mean']:.2f} "
            f"| {_pct(cg['exact_board_solve_rate']):.2f} "
            f"| {_pct(cg['cell_accuracy']):.2f} | {cg['latency_ms_mean']:.2f} |"
        )

    lines.extend(
        [
            "",
            "![Sampling Steps vs Accuracy](steps_vs_accuracy.svg)",
            "",
            "---",
            "",
            f"## Experiment 3 — Unmasking Strategy & Constraint Guidance Ablation "
            f"(Masked-DiT, steps={meta['default_steps']})",
            "",
            "| Strategy | Constraint Guidance | Exact Solve (%) | Cell Acc (%) | "
            "Constraint Valid (%) | Clues Preserved (%) | Avg Conflicts | Mean Latency (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for entry in exp3["strategies"]:
        g = entry["overall"]
        lines.append(
            f"| `{entry['strategy']}` | {'Yes' if entry['constraint_guidance'] else 'No'} "
            f"| {_pct(g['exact_board_solve_rate']):.2f} | {_pct(g['cell_accuracy']):.2f} "
            f"| {_pct(g['constraint_validity_rate']):.2f} "
            f"| {_pct(g['clue_preservation_rate']):.2f} "
            f"| {g['avg_conflicts']:.2f} | {g['latency_ms_mean']:.2f} |"
        )

    lines.extend(
        [
            "",
            "![Unmasking Strategy & Guidance Ablation](strategy_ablation.svg)",
            "",
        ]
    )
    return "\n".join(lines)


def _generate_charts(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    meta = summary["metadata"]
    exp1 = summary["experiment_1_model_comparison"]
    exp2 = summary["experiment_2_steps_curve"]
    exp3 = summary["experiment_3_strategy_ablation"]

    engine_tag = f"Engine: {meta['engine']} | N={meta['num_puzzles']} test puzzles"

    # Chart 1: Model comparison by rule family (Cell Accuracy & Exact Solve)
    rule_keys = list(exp1["masked_dit"]["by_rule"].keys())
    rule_labels = [RULE_SHORT_LABELS.get(rk, rk) for rk in rule_keys]
    masked_solve = [
        _pct(exp1["masked_dit"]["by_rule"][rk]["exact_board_solve_rate"]) for rk in rule_keys
    ]
    cont_solve = [
        _pct(exp1["continuous_ddpm"]["by_rule"][rk]["exact_board_solve_rate"]) for rk in rule_keys
    ]
    masked_cell = [_pct(exp1["masked_dit"]["by_rule"][rk]["cell_accuracy"]) for rk in rule_keys]
    cont_cell = [_pct(exp1["continuous_ddpm"]["by_rule"][rk]["cell_accuracy"]) for rk in rule_keys]

    has_nonzero_solve = any(v > 0.0 for v in (*masked_solve, *cont_solve))
    if has_nonzero_solve:
        chart1_series = [
            ("Masked-DiT Solve %", masked_solve, PALETTE[0]),
            ("Continuous-DDPM Solve %", cont_solve, PALETTE[1]),
            ("Masked-DiT Cell Acc %", masked_cell, PALETTE[2]),
            ("Continuous-DDPM Cell Acc %", cont_cell, PALETTE[3]),
        ]
    else:
        chart1_series = [
            ("Masked-DiT Cell Acc %", masked_cell, PALETTE[0]),
            ("Continuous-DDPM Cell Acc %", cont_cell, PALETTE[1]),
        ]

    chart1_path = out_dir / "model_comparison_by_rule.svg"
    chart1_path.write_text(
        render_grouped_bar_svg(
            title="Experiment 1: Masked-DiT vs Continuous-DDPM by Rule Family",
            subtitle=f"{engine_tag} | steps={meta['default_steps']} | 5 ID families + OOD combo",
            categories=rule_labels,
            series=chart1_series,
            y_label="Accuracy (%)",
            y_max=None,
        ),
        encoding="utf-8",
    )

    # Chart 2: Steps vs Accuracy curve (dual-panel: Exact Solve % + Cell Accuracy %)
    curve = exp2["curve"]
    x_labels = [str(row["steps"]) for row in curve]
    chart2_path = out_dir / "steps_vs_accuracy.svg"
    chart2_path.write_text(
        render_dual_line_svg(
            title="Experiment 2: Diffusion Sampling Steps vs Accuracy",
            subtitle=f"{engine_tag} | Masked-DiT (margin) vs Continuous-DDPM (DDIM)",
            x_labels=x_labels,
            left_title="Exact Board Solve Rate (%)",
            left_series=[
                (
                    "Masked-DiT",
                    [_pct(r["masked_dit"]["exact_board_solve_rate"]) for r in curve],
                    PALETTE[0],
                ),
                (
                    "Continuous-DDPM",
                    [_pct(r["continuous_ddpm"]["exact_board_solve_rate"]) for r in curve],
                    PALETTE[1],
                ),
            ],
            right_title="Blank Cell Accuracy (%)",
            right_series=[
                (
                    "Masked-DiT",
                    [_pct(r["masked_dit"]["cell_accuracy"]) for r in curve],
                    PALETTE[0],
                ),
                (
                    "Continuous-DDPM",
                    [_pct(r["continuous_ddpm"]["cell_accuracy"]) for r in curve],
                    PALETTE[1],
                ),
            ],
        ),
        encoding="utf-8",
    )

    # Chart 3: Strategy & constraint guidance ablation
    strat_entries = exp3["strategies"]
    strat_labels = [
        "Margin +\nGuidance" if e["constraint_guidance"] else e["strategy"].title()
        for e in strat_entries
    ]
    chart3_path = out_dir / "strategy_ablation.svg"
    chart3_path.write_text(
        render_grouped_bar_svg(
            title="Experiment 3: Masked-DiT Unmasking Strategy & Guidance Ablation",
            subtitle=f"{engine_tag} | steps={meta['default_steps']}",
            categories=strat_labels,
            series=[
                (
                    "Exact Solve %",
                    [_pct(e["overall"]["exact_board_solve_rate"]) for e in strat_entries],
                    PALETTE[0],
                ),
                (
                    "Cell Acc %",
                    [_pct(e["overall"]["cell_accuracy"]) for e in strat_entries],
                    PALETTE[1],
                ),
                (
                    "Constraint Valid %",
                    [_pct(e["overall"]["constraint_validity_rate"]) for e in strat_entries],
                    PALETTE[2],
                ),
            ],
            y_label="Percentage (%)",
            y_max=None,
        ),
        encoding="utf-8",
    )
    return [chart1_path, chart2_path, chart3_path]


def _parse_steps_list(raw: str) -> list[int]:
    steps: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        val = int(s)
        if val < 1:
            raise ValueError(f"Step counts must be >= 1, got {val}.")
        if val not in steps:
            steps.append(val)
    if not steps:
        raise ValueError("Provide at least one sampling step count in --steps-curve.")
    return steps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ablations",
        description="Run Stage 3 scientific ablations and generate JSON/Markdown/SVG reports.",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "cpp", "python"),
        default="auto",
        help="Inference backend: 'cpp' (sudoku-cli), 'python' (benchmark_bridge), or 'auto'.",
    )
    parser.add_argument(
        "--cli-bin",
        type=Path,
        default=DEFAULT_CLI_BIN,
        help="Path to compiled C++20 sudoku-cli binary.",
    )
    parser.add_argument(
        "--masked-model",
        type=Path,
        default=None,
        help="Path to Masked-DiT .sdif (defaults to trained export, else smoke).",
    )
    parser.add_argument(
        "--continuous-model",
        type=Path,
        default=None,
        help="Path to Continuous-DDPM .sdif (defaults to trained export, else smoke).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing Stage 1 dataset.sqlite.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for JSON, Markdown report, and SVG charts.",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=120,
        help="Number of stratified puzzles to evaluate (<=0 uses full split).",
    )
    parser.add_argument(
        "--default-steps",
        type=int,
        default=32,
        help="Sampling steps for Experiment 1 & Experiment 3 (default: 32).",
    )
    parser.add_argument(
        "--steps-curve",
        default="1,2,4,8,16,32,64",
        help="Comma-separated sampling steps for Experiment 2 (default: 1,2,4,8,16,32,64).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for dataset sampling and diffusion sampling.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.default_steps < 1:
        raise ValueError(f"--default-steps must be >= 1, got {args.default_steps}.")
    steps_curve = _parse_steps_list(args.steps_curve)

    cli_bin = args.cli_bin.expanduser().resolve()
    if args.engine == "cpp":
        if not cli_bin.is_file():
            raise FileNotFoundError(
                f"C++20 sudoku-cli not found at {cli_bin}. Build 04_inference_cpp first "
                "or pass --engine python."
            )
        engine = "cpp"
    elif args.engine == "python":
        engine = "python"
    else:
        if cli_bin.is_file():
            engine = "cpp"
        else:
            print(
                f"[warn] C++20 sudoku-cli not found at {cli_bin}; falling back to --engine python.",
                file=sys.stderr,
            )
            engine = "python"

    masked_path, masked_source = _resolve_model_path(args.masked_model, "masked")
    cont_path, cont_source = _resolve_model_path(args.continuous_model, "continuous")

    masked_meta = {**_read_sdif_metadata(masked_path), "source": masked_source}
    cont_meta = {**_read_sdif_metadata(cont_path), "source": cont_source}

    db_path = args.data_dir.expanduser().resolve() / "dataset.sqlite"
    store = DatasetStore(db_path)
    if not store.exists():
        raise FileNotFoundError(f"Stage 1 dataset SQLite DB not found at {db_path}.")

    records = store.sample_for_benchmark(
        split=args.split,
        limit=args.limit,
        stratified=True,
        seed=args.seed,
    )
    if not records:
        raise RuntimeError(f"No puzzles found in {db_path} for split={args.split!r}.")
    tasks = [BenchmarkTask.from_puzzle_record(rec) for rec in records]

    print(
        f"[ablations] engine={engine} | puzzles={len(tasks)} | "
        f"masked={masked_path.name} ({masked_source}) | "
        f"continuous={cont_path.name} ({cont_source})"
    )

    # Experiment 1: Model comparison at default_steps
    print(f"[exp1] Evaluating Masked-DiT & Continuous-DDPM (steps={args.default_steps})...")
    exp1_masked = evaluate_configuration(
        engine=engine,
        cli_bin=cli_bin,
        model_path=masked_path,
        model_type="masked",
        tasks=tasks,
        steps=args.default_steps,
        strategy="margin",
        guidance=False,
        seed=args.seed,
    )
    exp1_cont = evaluate_configuration(
        engine=engine,
        cli_bin=cli_bin,
        model_path=cont_path,
        model_type="continuous",
        tasks=tasks,
        steps=args.default_steps,
        strategy="margin",
        guidance=False,
        seed=args.seed,
    )

    # Experiment 2: Steps vs Accuracy curve
    print(f"[exp2] Running steps curve: {steps_curve}...")
    curve_rows: list[dict[str, Any]] = []
    for step_count in steps_curve:
        if step_count == args.default_steps:
            m_metrics = exp1_masked
            c_metrics = exp1_cont
        else:
            m_metrics = evaluate_configuration(
                engine=engine,
                cli_bin=cli_bin,
                model_path=masked_path,
                model_type="masked",
                tasks=tasks,
                steps=step_count,
                strategy="margin",
                guidance=False,
                seed=args.seed,
            )
            c_metrics = evaluate_configuration(
                engine=engine,
                cli_bin=cli_bin,
                model_path=cont_path,
                model_type="continuous",
                tasks=tasks,
                steps=step_count,
                strategy="margin",
                guidance=False,
                seed=args.seed,
            )
        curve_rows.append(
            {
                "steps": step_count,
                "masked_dit": m_metrics["overall"],
                "continuous_ddpm": c_metrics["overall"],
            }
        )

    # Experiment 3: Unmasking strategy & constraint guidance ablation
    print(f"[exp3] Running unmasking strategy & guidance ablation (steps={args.default_steps})...")
    strategy_rows: list[dict[str, Any]] = []
    for label, strategy, guidance in STRATEGY_CONFIGS:
        if strategy == "margin" and not guidance:
            s_metrics = exp1_masked
        else:
            s_metrics = evaluate_configuration(
                engine=engine,
                cli_bin=cli_bin,
                model_path=masked_path,
                model_type="masked",
                tasks=tasks,
                steps=args.default_steps,
                strategy=strategy,
                guidance=guidance,
                seed=args.seed,
            )
        strategy_rows.append(
            {
                "label": label,
                "strategy": strategy,
                "constraint_guidance": guidance,
                "overall": s_metrics["overall"],
                "in_distribution": s_metrics["in_distribution"],
                "ood_rules": s_metrics["ood_rules"],
            }
        )

    summary: dict[str, Any] = {
        "metadata": {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "engine": engine,
            "cli_bin": str(cli_bin) if engine == "cpp" else None,
            "split": args.split,
            "num_puzzles": len(tasks),
            "default_steps": args.default_steps,
            "steps_curve": steps_curve,
            "seed": args.seed,
            "models": {
                "masked_dit": masked_meta,
                "continuous_ddpm": cont_meta,
            },
        },
        "experiment_1_model_comparison": {
            "masked_dit": exp1_masked,
            "continuous_ddpm": exp1_cont,
        },
        "experiment_2_steps_curve": {
            "steps": steps_curve,
            "curve": curve_rows,
        },
        "experiment_3_strategy_ablation": {
            "steps": args.default_steps,
            "strategies": strategy_rows,
        },
    }

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "ablations_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    chart_paths = _generate_charts(summary, out_dir)

    md_path = out_dir / "EVAL_REPORT.md"
    md_path.write_text(_format_markdown_report(summary), encoding="utf-8")

    print(f"[ablations] Wrote JSON:     {json_path}")
    print(f"[ablations] Wrote Report:   {md_path}")
    for cp in chart_paths:
        print(f"[ablations] Wrote Chart:    {cp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
