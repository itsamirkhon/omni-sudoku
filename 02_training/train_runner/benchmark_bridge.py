"""Stage 1 PythonScriptAdapter bridge for benchmarking trained Sudoku diffusion models.

Environment variables:
    SDIF_MODEL_PATH: Path to exported `.sdif` weights (preferred).
    PT_MODEL_PATH: Fallback path to a `.pt` training checkpoint.
    DIFFUSION_STEPS: Sampling steps (default: 32).
    MASKED_STRATEGY: Masked-DiT unmasking strategy (default: "margin").
    CONSTRAINT_GUIDANCE: "1"/"true" enables peer-digit logit masking for Masked-DiT (default: "0").
    DIFFUSION_SEED: Sampling seed for deterministic evaluation (default: 42).
    DIFFUSION_DEVICE: Target device ("auto", "cpu", "cuda"; default: "auto").
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from backbone.config import DiTConfig
from backbone.model import SudokuDiT
from continuous_ddpm.diffusion import sample_ddim
from export_sdif.exporter import load_model_from_sdif
from masked_diffusion.diffusion import sample_masked
from rules.registry import encode_rule_mask
from solver_generator.board import array_to_grid, grid_to_array

_MODEL_CACHE: dict[tuple[str, int, str], SudokuDiT] = {}


def clear_model_cache() -> None:
    """Clear the cached diffusion model(s) loaded by this bridge."""
    _MODEL_CACHE.clear()


def _resolve_device() -> torch.device:
    spec = os.environ.get("DIFFUSION_DEVICE", "auto").strip().lower()
    if not spec or spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_int_env(name: str, default: int, *, min_value: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = int(raw.strip())
    if min_value is not None and val < min_value:
        raise ValueError(f"Environment variable {name} must be >= {min_value}, got {val}.")
    return val


def _load_model_from_pt(pt_path: Path) -> SudokuDiT:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_config" not in ckpt:
        raise ValueError(f"Checkpoint {pt_path} does not contain a valid 'model_config' dict.")
    cfg = DiTConfig(**ckpt["model_config"])
    model = SudokuDiT(cfg)
    state = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict")
    if state is None:
        raise ValueError(
            f"Checkpoint {pt_path} has neither 'ema_state_dict' nor 'model_state_dict'."
        )
    model.load_state_dict(state)
    return model.eval()


def _get_model() -> tuple[SudokuDiT, torch.device]:
    sdif_env = os.environ.get("SDIF_MODEL_PATH", "").strip()
    pt_env = os.environ.get("PT_MODEL_PATH", "").strip()
    if not sdif_env and not pt_env:
        raise ValueError(
            "Set SDIF_MODEL_PATH (or PT_MODEL_PATH) before invoking benchmark_bridge.py."
        )

    use_sdif = bool(sdif_env)
    model_path = Path(sdif_env if use_sdif else pt_env).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Diffusion model file not found: {model_path}")

    device = _resolve_device()
    cache_key = (str(model_path), model_path.stat().st_mtime_ns, str(device))
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached, device

    if use_sdif:
        model = load_model_from_sdif(model_path, map_location="cpu")
    else:
        model = _load_model_from_pt(model_path)

    model = model.to(device).eval()
    _MODEL_CACHE.clear()
    _MODEL_CACHE[cache_key] = model
    return model, device


@torch.no_grad()
def solve_batch(tasks: list[dict[str, Any]]) -> list[str]:
    """Solve a batch of Stage 1 PythonScriptAdapter task dicts and return 81-char grid strings."""
    if not tasks:
        return []

    model, device = _get_model()
    steps = _parse_int_env("DIFFUSION_STEPS", 32, min_value=1)
    strategy = os.environ.get("MASKED_STRATEGY", "margin").strip() or "margin"
    constraint_guidance = _parse_bool_env("CONSTRAINT_GUIDANCE", default=False)
    seed = _parse_int_env("DIFFUSION_SEED", 42)

    puzzles_np = np.stack([grid_to_array(str(task["puzzle"])) for task in tasks], axis=0)
    rule_masks_np = np.stack(
        [
            encode_rule_mask(
                task.get("rules")
                or task.get("rule_ids")
                or task.get("rule_key")
                or ("classic",)
            )
            for task in tasks
        ],
        axis=0,
    )

    puzzles = torch.from_numpy(puzzles_np).to(device=device, dtype=torch.long)
    rule_masks = torch.from_numpy(rule_masks_np).to(device=device, dtype=torch.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if model.config.model_type == "masked":
        preds, _ = sample_masked(
            model,
            puzzles,
            rule_masks,
            steps=steps,
            strategy=strategy,
            temperature=0.0,
            constraint_guidance=constraint_guidance,
            generator=gen,
        )
    else:
        preds, _ = sample_ddim(
            model,
            puzzles,
            rule_masks,
            steps=steps,
            eta=0.0,
            generator=gen,
        )

    preds_np = preds.cpu().numpy()
    return [array_to_grid(preds_np[i]) for i in range(preds_np.shape[0])]


def solve(puzzle: str, rules: Iterable[str] | str = ("classic",)) -> str:
    """Solve a single Sudoku puzzle string conditioned on `rules`."""
    return solve_batch([{"puzzle": puzzle, "rules": rules}])[0]
