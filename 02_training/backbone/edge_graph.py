"""Batched 9-channel Sudoku constraint edge tensor builder backed by rules.registry."""

from __future__ import annotations

import numpy as np
import torch
from rules.registry import EDGE_CHANNEL_NAMES, RULE_ORDER, compile_rule_graph

# Maps each of the 9 channels in EDGE_CHANNEL_NAMES to its gating bit in RULE_ORDER:
#   0: self         -> bit 0 (classic)
#   1: same_row     -> bit 0 (classic)
#   2: same_col     -> bit 0 (classic)
#   3: same_box     -> bit 0 (classic)
#   4: main_diag    -> bit 1 (diagonal)
#   5: anti_diag    -> bit 1 (diagonal)
#   6: hyper_window -> bit 4 (hyper)
#   7: anti_king    -> bit 2 (anti_king)
#   8: anti_knight  -> bit 3 (anti_knight)
CHANNEL_TO_RULE_BIT: tuple[int, ...] = (0, 0, 0, 0, 1, 1, 4, 2, 3)

_EXPECTED_CHANNELS = (
    "self",
    "same_row",
    "same_col",
    "same_box",
    "main_diag",
    "anti_diag",
    "hyper_window",
    "anti_king",
    "anti_knight",
)
if EDGE_CHANNEL_NAMES != _EXPECTED_CHANNELS:
    raise RuntimeError(
        f"EDGE_CHANNEL_NAMES mismatch: expected {_EXPECTED_CHANNELS}, got {EDGE_CHANNEL_NAMES}."
    )


def _build_base_edge_masks() -> torch.Tensor:
    compiled_all = compile_rule_graph(RULE_ORDER)
    arr = np.array(compiled_all.edge_tensor, dtype=np.float32, copy=True)
    return torch.from_numpy(arr)


BASE_EDGE_MASKS: torch.Tensor = _build_base_edge_masks()
_CHANNEL_BIT_INDEX: torch.Tensor = torch.tensor(CHANNEL_TO_RULE_BIT, dtype=torch.long)
_DEVICE_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_device_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cached = _DEVICE_CACHE.get(device)
    if cached is None:
        cached = (BASE_EDGE_MASKS.to(device=device), _CHANNEL_BIT_INDEX.to(device=device))
        _DEVICE_CACHE[device] = cached
    return cached


def build_batch_edge_tensor(rule_masks: torch.Tensor) -> torch.Tensor:
    """Gate the 9 base Sudoku edge channels by each sample's 5-bit rule mask.

    Args:
        rule_masks: Tensor of shape ``[B, 5]`` aligned with ``RULE_ORDER``.

    Returns:
        ``float32`` tensor of shape ``[B, 9, 81, 81]`` on ``rule_masks.device``.
    """
    if rule_masks.ndim != 2 or rule_masks.shape[1] != len(RULE_ORDER):
        raise ValueError(
            f"Expected rule_masks of shape [B, {len(RULE_ORDER)}], "
            f"got {tuple(rule_masks.shape)}."
        )
    base_masks, channel_idx = _get_device_tables(rule_masks.device)
    gates = (rule_masks.index_select(1, channel_idx) != 0).to(dtype=torch.float32)
    return gates[:, :, None, None] * base_masks.unsqueeze(0)
