"""Training pipeline, dataset loader, CLI, and Stage 1 benchmark bridge for Sudoku diffusion."""

from __future__ import annotations

from train_runner.dataset import SudokuNPZDataset
from train_runner.trainer import PRESETS, TrainConfig, evaluate_model, train_model

__all__ = [
    "PRESETS",
    "SudokuNPZDataset",
    "TrainConfig",
    "evaluate_model",
    "train_model",
]
