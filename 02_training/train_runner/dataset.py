"""NPZ dataset loader with fast vectorized on-the-fly D4 x S9 symmetry augmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from rules.registry import RULE_ORDER
from solver_generator.board import _D4_MAPS
from torch.utils.data import Dataset

_REQUIRED_KEYS: tuple[str, ...] = (
    "puzzles",
    "solutions",
    "rule_masks",
    "difficulty_ids",
    "is_ood_rules",
)
_D4_INDEX_TENSOR: torch.Tensor = torch.tensor(_D4_MAPS, dtype=torch.long)


class SudokuNPZDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset backed by Stage 1 NPZ artifacts (`train.npz`/`val.npz`/`test.npz`)."""

    def __init__(self, npz_path: Path | str, augment: bool = False) -> None:
        self.npz_path = Path(npz_path).expanduser().resolve()
        if not self.npz_path.is_file():
            raise FileNotFoundError(f"NPZ dataset file not found: {self.npz_path}")

        self.augment = bool(augment)

        with np.load(self.npz_path) as data:
            missing = [k for k in _REQUIRED_KEYS if k not in data.files]
            if missing:
                raise ValueError(f"NPZ file {self.npz_path} is missing required keys: {missing}")

            puzzles = np.asarray(data["puzzles"], dtype=np.uint8)
            solutions = np.asarray(data["solutions"], dtype=np.uint8)
            rule_masks = np.asarray(data["rule_masks"], dtype=np.uint8)
            difficulty_ids = np.asarray(data["difficulty_ids"], dtype=np.uint8)
            is_ood_rules = np.asarray(data["is_ood_rules"], dtype=np.uint8)

        n = int(puzzles.shape[0])
        num_rules = len(RULE_ORDER)
        if puzzles.shape != (n, 81):
            raise ValueError(f"Expected puzzles shape (N, 81), got {puzzles.shape}.")
        if solutions.shape != (n, 81):
            raise ValueError(f"Expected solutions shape (N, 81), got {solutions.shape}.")
        if rule_masks.shape != (n, num_rules):
            raise ValueError(
                f"Expected rule_masks shape (N, {num_rules}), got {rule_masks.shape}."
            )
        if difficulty_ids.shape != (n,) or is_ood_rules.shape != (n,):
            raise ValueError(
                "Metadata arrays difficulty_ids and is_ood_rules must have shape (N,)."
            )

        self.puzzles = torch.from_numpy(puzzles.copy())
        self.solutions = torch.from_numpy(solutions.copy())
        self.rule_masks = torch.from_numpy(rule_masks.copy())
        self.difficulty_ids = difficulty_ids.copy()
        self.is_ood_rules = is_ood_rules.copy()

    def __len__(self) -> int:
        return int(self.puzzles.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        puzzle = self.puzzles[idx].to(dtype=torch.long)
        solution = self.solutions[idx].to(dtype=torch.long)
        rule_mask = self.rule_masks[idx].to(dtype=torch.float32)

        if self.augment:
            d4_idx = int(torch.randint(0, 8, (1,)).item())
            cell_map = _D4_INDEX_TENSOR[d4_idx]
            digit_lut = torch.empty(10, dtype=torch.long)
            digit_lut[0] = 0
            digit_lut[1:] = torch.randperm(9) + 1
            puzzle = digit_lut[puzzle[cell_map]]
            solution = digit_lut[solution[cell_map]]

        return {
            "puzzles": puzzle,
            "solutions": solution,
            "rule_masks": rule_mask,
            "difficulty_id": int(self.difficulty_ids[idx]),
            "is_ood_rules": int(self.is_ood_rules[idx]),
        }
