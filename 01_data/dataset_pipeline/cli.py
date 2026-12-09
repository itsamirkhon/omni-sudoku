"""CLI entrypoint (`sudoku-build-data`) for building multi-variant Sudoku datasets."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from dataset_pipeline.builder import PROFILE_CONFIGS, build_dataset
from dataset_pipeline.storage import default_artifacts_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sudoku-build-data",
        description="Build leak-free multi-variant Sudoku datasets (SQLite + NPZ + Audit Report).",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_CONFIGS.keys()),
        default="quick",
        help="Dataset size preset: 'quick' (~1k local) or 'full' (~105k with HF classic).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output artifacts directory (default: 01_data/artifacts).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument(
        "--classic-count",
        type=int,
        default=None,
        help="Override number of classic Sudoku puzzles.",
    )
    parser.add_argument(
        "--variant-count",
        type=int,
        default=None,
        help="Override number of puzzles per single-variant rule family.",
    )
    parser.add_argument(
        "--ood-count",
        type=int,
        default=None,
        help="Override number of OOD (classic+diagonal+anti_king) puzzles.",
    )
    hf_group = parser.add_mutually_exclusive_group()
    hf_group.add_argument(
        "--use-hf-classic",
        action="store_true",
        help="Load classic puzzles from HuggingFace `sapientinc/sudoku-extreme`.",
    )
    hf_group.add_argument(
        "--no-hf-classic",
        action="store_true",
        help="Generate classic puzzles locally instead of loading from HuggingFace.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full JSON audit report to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = PROFILE_CONFIGS[args.profile]
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    if args.classic_count is not None:
        cfg = replace(cfg, classic_count=args.classic_count)
    if args.variant_count is not None:
        cfg = replace(
            cfg,
            variant_counts={rk: args.variant_count for rk in cfg.variant_counts},
        )
    if args.ood_count is not None:
        cfg = replace(cfg, ood_count=args.ood_count)
    if args.use_hf_classic:
        cfg = replace(cfg, use_hf_classic=True)
    elif args.no_hf_classic:
        cfg = replace(cfg, use_hf_classic=False)

    out_dir = args.output_dir.expanduser().resolve() if args.output_dir else default_artifacts_dir()

    try:
        report, paths = build_dataset(cfg, output_dir=out_dir)
    except (ValueError, RuntimeError) as exc:
        print(f"Error building dataset: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    leak = report["leakage"]
    print(f"Built dataset profile={report['profile']} total={report['total_puzzles']} -> {out_dir}")
    print(
        f"Splits: train={report['splits']['train']['count']}  "
        f"val={report['splits']['val']['count']}  "
        f"test={report['splits']['test']['count']}  "
        f"(ood={report['ood_puzzles']})"
    )
    print(
        f"Leakage Audit: {'PASS' if leak['passed'] else 'FAIL'} "
        f"(overlap={leak['total_overlap']}, rate={leak['leakage_rate']:.6f}, "
        f"ood_in_train_or_val={leak['ood_in_train_or_val']})"
    )
    print("Rule Families:")
    for rk, info in report["by_rule"].items():
        tag = " [OOD]" if info["is_ood_rules"] else ""
        print(
            f"  {rk:<28s} total={info['count']:<5d} "
            f"(train={info['train']}, val={info['val']}, test={info['test']}){tag}"
        )
    print(f"Difficulty Tiers: {report['by_difficulty']}")
    print(f"Artifacts: {', '.join(p.name for p in paths.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
