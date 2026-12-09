"""CLI entry point for `sudoku-export-sdif`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from backbone.config import DiTConfig
from backbone.model import SudokuDiT

from export_sdif.exporter import export_model_to_sdif, export_parity_fixture


def _extract_model_from_checkpoint(checkpoint_path: Path, use_ema: bool = True) -> SudokuDiT:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt: Any = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(
            f"Expected checkpoint dict in {checkpoint_path}, got {type(ckpt).__name__}."
        )

    raw_cfg = ckpt.get("model_config") or ckpt.get("config")
    if isinstance(raw_cfg, DiTConfig):
        config = raw_cfg
    elif isinstance(raw_cfg, dict):
        config = DiTConfig.from_dict(raw_cfg)
    else:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is missing 'model_config'/'config' metadata."
        )

    state_dict: dict[str, torch.Tensor] | None = None
    if use_ema and isinstance(ckpt.get("ema_state_dict"), dict):
        state_dict = ckpt["ema_state_dict"]
    elif isinstance(ckpt.get("model_state_dict"), dict):
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt.get("state_dict"), dict):
        state_dict = ckpt["state_dict"]

    if state_dict is None:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not contain 'ema_state_dict', "
            "'model_state_dict', or 'state_dict'."
        )

    model = SudokuDiT(config)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sudoku-export-sdif",
        description="Export a trained SudokuDiT PyTorch checkpoint to .sdif v1 binary format.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a PyTorch .pt checkpoint containing model config and weights.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for the exported .sdif binary file.",
    )
    parser.add_argument(
        "--parity-out",
        type=Path,
        default=None,
        help="Optional output path for a deterministic C++20 parity_fixture.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for parity fixture generation (default: 42).",
    )
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="Export raw model_state_dict instead of ema_state_dict when both exist.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model = _extract_model_from_checkpoint(args.checkpoint, use_ema=not args.no_ema)
    sdif_path = export_model_to_sdif(model, args.out)
    size_mb = sdif_path.stat().st_size / (1024 * 1024)
    print(f"Exported {model.config.model_type} SudokuDiT -> {sdif_path} ({size_mb:.2f} MiB)")

    if args.parity_out is not None:
        fixture_path = export_parity_fixture(model, args.parity_out, seed=args.seed)
        print(f"Exported C++20 parity fixture -> {fixture_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
