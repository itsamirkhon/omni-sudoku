"""CLI entrypoint (`sudoku-train`) for training Sudoku diffusion models."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from train_runner.trainer import PRESETS, train_model


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sudoku-train",
        description="Train Masked-DiT or Continuous-DDPM rule-conditioned Sudoku models.",
    )
    parser.add_argument(
        "--model",
        choices=("masked", "continuous"),
        default="masked",
        help="Diffusion family to train ('masked' or 'continuous').",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="smoke",
        help="Training hyperparameter preset ('smoke' or 'colab-l4').",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("01_data/artifacts"),
        help="Directory containing train.npz and val.npz.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for checkpoints, metrics.jsonl, best.sdif, and parity_fixture.json.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to an existing checkpoint (.pt) to resume training from.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override total epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override peak learning rate.")
    parser.add_argument("--device", default=None, help="Target device ('auto', 'cpu', 'cuda').")
    parser.add_argument(
        "--amp",
        choices=("auto", "bf16", "fp16", "none"),
        default=None,
        help="Override mixed-precision mode.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument(
        "--val-eval-samples",
        type=int,
        default=None,
        help="Override number of validation puzzles sampled per eval.",
    )
    parser.add_argument(
        "--val-steps",
        type=int,
        default=None,
        help="Override diffusion sampling steps during validation.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=None,
        help="Save latest checkpoint every N epochs (best checkpoints are always saved).",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable on-the-fly D4 x S9 symmetry augmentation during training.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON training summary to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `sudoku-train`."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else Path("02_training/artifacts") / f"{args.model}_{args.preset}"
    )

    cfg = replace(
        PRESETS[args.preset],
        model_type=args.model,
        data_dir=args.data_dir,
        out_dir=out_dir,
        resume=args.resume,
    )
    if args.epochs is not None:
        cfg = replace(cfg, epochs=args.epochs)
    if args.batch_size is not None:
        cfg = replace(cfg, batch_size=args.batch_size)
    if args.lr is not None:
        cfg = replace(cfg, lr=args.lr)
    if args.device is not None:
        cfg = replace(cfg, device=args.device)
    if args.amp is not None:
        cfg = replace(cfg, amp=args.amp)
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    if args.val_eval_samples is not None:
        cfg = replace(cfg, val_eval_samples=args.val_eval_samples)
    if args.val_steps is not None:
        cfg = replace(cfg, val_steps=args.val_steps)
    if args.save_every is not None:
        cfg = replace(cfg, save_every=args.save_every)
    if args.no_augment:
        cfg = replace(cfg, augment=False)

    try:
        summary = train_model(cfg)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print(
        f"Training complete: model={summary['model_type']} ({summary['model_size']}) "
        f"device={summary['device']} amp={summary['amp_dtype']} "
        f"epochs={summary['epochs_completed']} steps={summary['global_step']}"
    )
    print(
        f"Best val: exact_solve={summary['best_exact_solve'] * 100.0:.2f}%  "
        f"cell_acc={summary['best_cell_acc'] * 100.0:.2f}%"
    )
    print(f"Exported SDIF:    {summary['best_sdif']}")
    print(f"Parity fixture:   {summary['parity_fixture']}")
    print(f"Metrics log:      {summary['metrics_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
