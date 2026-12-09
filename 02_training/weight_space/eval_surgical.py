"""Honest 3-way blind evaluation via C++20 `sudoku-cli` (steps=32, margin, guidance=0).

Compares:
  1. Baseline Trained Masked-DiT (`masked_dit.sdif`)
  2. Surgical Weight-Edited Masked-DiT (`masked_dit_surgical.sdif`, <0.5% weights modified)
  3. From-Scratch Weight-Space Programmed Masked-DiT (`wsp_masked.sdif`, 0 training data)

On two untouched benchmarks:
  - Held-out Stage 3 60-puzzle test set (`dataset.sqlite`, split="test", seed=42).
  - Fresh 48-puzzle unseen test set (`seed=20261203`) with 2 brand-new OOD rule combos.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in ("01_data", "02_training", "03_evals/ablations"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_core.metrics import aggregate_metrics, evaluate_prediction  # noqa: E402
from benchmark_core.protocol import BenchmarkTask  # noqa: E402
from dataset_pipeline.storage import DatasetStore  # noqa: E402
from rules.prompts import render_rule_prompt  # noqa: E402
from run_ablations import _solve_with_cpp_cli  # noqa: E402
from solver_generator.generator import generate_puzzle  # noqa: E402

CLI_BIN = REPO_ROOT / "04_inference_cpp" / "build" / "sudoku-cli"
EXPORTS_DIR = REPO_ROOT / "02_training" / "artifacts" / "exports"
BASE_SDIF = EXPORTS_DIR / "masked_dit.sdif"
SURG_SDIF = EXPORTS_DIR / "masked_dit_surgical.sdif"
WSP_SDIF = EXPORTS_DIR / "wsp_masked.sdif"
DB_PATH = REPO_ROOT / "01_data" / "artifacts" / "dataset.sqlite"


def run_eval(model_path: Path, tasks: list[BenchmarkTask]) -> dict[str, Any]:
    preds = _solve_with_cpp_cli(
        CLI_BIN,
        model_path,
        "masked",
        tasks,
        steps=32,
        strategy="margin",
        guidance=False,
        seed=42,
    )
    evaluated = [evaluate_prediction(t, p) for t, p in zip(tasks, preds, strict=True)]
    return aggregate_metrics(evaluated)


def make_unseen_benchmark(seed: int = 20261203) -> list[BenchmarkTask]:
    rng = random.Random(seed)
    diffs = ("easy", "medium", "hard", "extreme", "hard", "medium")
    specs = [
        ("classic", diffs, False),
        ("classic+diagonal", diffs, False),
        ("classic+anti_king", diffs, False),
        ("classic+anti_knight", diffs, False),
        ("classic+hyper", diffs, False),
        ("classic+diagonal+anti_king", diffs, True),
        ("classic+diagonal+anti_knight", diffs, True),
        ("classic+anti_king+hyper", diffs, True),
    ]
    tasks: list[BenchmarkTask] = []
    idx = 0
    for rk, diffs, is_ood in specs:
        for d in diffs:
            idx += 1
            g = generate_puzzle(rk, rng=rng, target_difficulty=d, max_attempts=10)
            tasks.append(
                BenchmarkTask(
                    puzzle_id=f"unseen_{idx:03d}",
                    puzzle=g.puzzle,
                    solution=g.solution,
                    rule_ids=g.rule_ids,
                    rule_key=g.rule_key,
                    rule_prompt=render_rule_prompt(g.rule_ids),
                    difficulty=g.difficulty,
                    is_ood_rules=is_ood,
                )
            )
    return tasks


def _fmt_triple(b: dict[str, Any], s: dict[str, Any], w: dict[str, Any]) -> str:
    b_s = b["exact_board_solve_rate"]
    s_s = s["exact_board_solve_rate"]
    w_s = w["exact_board_solve_rate"]
    b_a, s_a, w_a = b["cell_accuracy"], s["cell_accuracy"], w["cell_accuracy"]
    b_c, s_c, w_c = b["avg_conflicts"], s["avg_conflicts"], w["avg_conflicts"]
    return (
        f"Solve {b_s*100:5.1f}% | {s_s*100:5.1f}% | {w_s*100:5.1f}%   "
        f"Acc {b_a*100:5.1f}% | {s_a*100:5.1f}% | {w_a*100:5.1f}%   "
        f"Conf {b_c:4.2f} | {s_c:4.2f} | {w_c:4.2f}"
    )


def print_3way(
    title: str, m_b: dict[str, Any], m_s: dict[str, Any], m_w: dict[str, Any]
) -> None:
    print(f"\n==================== {title} ====================")
    print("  [Columns: Baseline | Surgical(0.445%) | WSP(From-Scratch)]")
    for section, label in (
        ("overall", "Overall"),
        ("in_distribution", "In-Distribution"),
        ("ood_rules", "OOD Rules"),
    ):
        b, s, w = m_b[section], m_s[section], m_w[section]
        if b["count"] == 0:
            continue
        print(f"  {label:16s} (n={b['count']:2d}): {_fmt_triple(b, s, w)}")

    print("\n  By Rule Family:")
    for rk in m_b["by_rule"]:
        b, s, w = m_b["by_rule"][rk], m_s["by_rule"][rk], m_w["by_rule"][rk]
        print(f"    {rk:30s} (n={b['count']:2d}): {_fmt_triple(b, s, w)}")

    print("\n  By Difficulty:")
    for diff in ("easy", "medium", "hard", "extreme"):
        if diff not in m_b["by_difficulty"]:
            continue
        b = m_b["by_difficulty"][diff]
        s = m_s["by_difficulty"][diff]
        w = m_w["by_difficulty"][diff]
        print(f"    {diff:8s} (n={b['count']:2d}): {_fmt_triple(b, s, w)}")


def main() -> None:
    if "--unseen-only" not in sys.argv:
        store = DatasetStore(DB_PATH)
        records = store.sample_for_benchmark(split="test", limit=60, stratified=True, seed=42)
        heldout_tasks = [BenchmarkTask.from_puzzle_record(r) for r in records]
        print(
            f"Loaded held-out Stage 3 test subset: {len(heldout_tasks)} puzzles "
            "(split=test, seed=42)"
        )

        m_b60 = run_eval(BASE_SDIF, heldout_tasks)
        m_s60 = run_eval(SURG_SDIF, heldout_tasks)
        m_w60 = run_eval(WSP_SDIF, heldout_tasks)
        print_3way("HELD-OUT STAGE 3 BENCHMARK (60 puzzles)", m_b60, m_s60, m_w60)

    print(
        "\nGenerating 48 fresh unseen puzzles (seed=20261203, "
        "including 2 brand-new OOD rule combos)..."
    )
    unseen_tasks = make_unseen_benchmark(seed=20261203)
    m_b48 = run_eval(BASE_SDIF, unseen_tasks)
    m_s48 = run_eval(SURG_SDIF, unseen_tasks)
    m_w48 = run_eval(WSP_SDIF, unseen_tasks)
    print_3way("FRESH UNSEEN BENCHMARK + NEW OOD RULES (48 puzzles)", m_b48, m_s48, m_w48)


if __name__ == "__main__":
    main()
