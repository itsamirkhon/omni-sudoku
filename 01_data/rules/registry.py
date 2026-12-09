"""Rule registry, canonical encoding, and graph compilation for multi-variant Sudoku."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

RULE_ORDER: tuple[str, ...] = (
    "classic",
    "diagonal",
    "anti_king",
    "anti_knight",
    "hyper",
)

EDGE_CHANNEL_NAMES: tuple[str, ...] = (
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

DEFAULT_RULE_FAMILIES: tuple[tuple[str, ...], ...] = (
    ("classic",),
    ("classic", "diagonal"),
    ("classic", "anti_king"),
    ("classic", "anti_knight"),
    ("classic", "hyper"),
)

OOD_RULE_COMBO: tuple[str, ...] = ("classic", "diagonal", "anti_king")

# Four 3x3 inner Windoku / Hyper Sudoku windows (0-indexed rows/cols: 1..3 and 5..7).
HYPER_WINDOWS: tuple[tuple[int, ...], ...] = (
    tuple(r * 9 + c for r in range(1, 4) for c in range(1, 4)),
    tuple(r * 9 + c for r in range(1, 4) for c in range(5, 8)),
    tuple(r * 9 + c for r in range(5, 8) for c in range(1, 4)),
    tuple(r * 9 + c for r in range(5, 8) for c in range(5, 8)),
)

MAIN_DIAGONAL: tuple[int, ...] = tuple(i * 9 + i for i in range(9))
ANTI_DIAGONAL: tuple[int, ...] = tuple(i * 9 + (8 - i) for i in range(9))

_RULE_INDEX: dict[str, int] = {rule_id: idx for idx, rule_id in enumerate(RULE_ORDER)}


@dataclass(frozen=True)
class RuleSpec:
    """Declarative specification for a single Sudoku constraint rule."""

    id: str
    bit_index: int
    name: str
    short_description: str
    prompt_instruction: str
    edge_channels: tuple[str, ...]
    is_house_rule: bool
    color: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "bit_index": self.bit_index,
            "name": self.name,
            "short_description": self.short_description,
            "prompt_instruction": self.prompt_instruction,
            "edge_channels": list(self.edge_channels),
            "is_house_rule": self.is_house_rule,
            "color": self.color,
        }


RULE_SPECS: dict[str, RuleSpec] = {
    "classic": RuleSpec(
        id="classic",
        bit_index=0,
        name="Classic Sudoku",
        short_description="Each row, column, and 3x3 box contains digits 1-9 exactly once.",
        prompt_instruction=(
            "Classic Sudoku: Every row (1-9), every column (1-9), and every 3x3 box "
            "must contain each digit from 1 to 9 exactly once."
        ),
        edge_channels=("same_row", "same_col", "same_box"),
        is_house_rule=True,
        color="#3b82f6",
    ),
    "diagonal": RuleSpec(
        id="diagonal",
        bit_index=1,
        name="Diagonal (Sudoku-X)",
        short_description=(
            "Both main diagonals (top-left to bottom-right and top-right to bottom-left) "
            "contain digits 1-9."
        ),
        prompt_instruction=(
            "Diagonal (Sudoku-X): Both the main diagonal (r == c, cells R1C1..R9C9) and the "
            "anti-diagonal (r + c == 10, cells R1C9..R9C1) must each contain digits 1 to 9 once."
        ),
        edge_channels=("main_diag", "anti_diag"),
        is_house_rule=True,
        color="#a855f7",
    ),
    "anti_king": RuleSpec(
        id="anti_king",
        bit_index=2,
        name="Anti-King",
        short_description=(
            "No two cells separated by a chess king's move (including diagonally adjacent) "
            "share a digit."
        ),
        prompt_instruction=(
            "Anti-King: No two cells separated by a single chess king's move "
            "(max(|dr|, |dc|) == 1, including diagonally adjacent cells) may share a digit."
        ),
        edge_channels=("anti_king",),
        is_house_rule=False,
        color="#f59e0b",
    ),
    "anti_knight": RuleSpec(
        id="anti_knight",
        bit_index=3,
        name="Anti-Knight",
        short_description="No two cells separated by a chess knight's move share a digit.",
        prompt_instruction=(
            "Anti-Knight: No two cells separated by a chess knight's move "
            "((|dr|, |dc|) in {(1, 2), (2, 1)}) may contain the same digit."
        ),
        edge_channels=("anti_knight",),
        is_house_rule=False,
        color="#ec4899",
    ),
    "hyper": RuleSpec(
        id="hyper",
        bit_index=4,
        name="Hyper (Windoku)",
        short_description=(
            "Four shaded inner 3x3 windows (rows/cols 2-4 and 6-8) each contain digits 1-9."
        ),
        prompt_instruction=(
            "Hyper Sudoku (Windoku): Each of the four inner 3x3 windows — "
            "R2-R4 x C2-C4, R2-R4 x C6-C8, R6-R8 x C2-C4, and R6-R8 x C6-C8 (1-indexed) — "
            "must contain each digit from 1 to 9 exactly once."
        ),
        edge_channels=("hyper_window",),
        is_house_rule=True,
        color="#10b981",
    ),
}


def normalize_rule_ids(rule_ids: Iterable[str] | str) -> tuple[str, ...]:
    """Validate, canonicalize, and ensure 'classic' is present in canonical RULE_ORDER."""
    if isinstance(rule_ids, str):
        raw_items = [part.strip() for part in rule_ids.replace(",", "+").split("+") if part.strip()]
    else:
        raw_items = [str(item).strip() for item in rule_ids if str(item).strip()]

    active: set[str] = {"classic"}
    for item in raw_items:
        lowered = item.lower()
        if lowered not in _RULE_INDEX:
            raise ValueError(
                f"Unknown rule id {item!r}. Expected subset of {RULE_ORDER}."
            )
        active.add(lowered)

    return tuple(rule_id for rule_id in RULE_ORDER if rule_id in active)


def rule_ids_to_key(rule_ids: Iterable[str] | str) -> str:
    """Return canonical '+'-delimited rule key (e.g., 'classic+diagonal')."""
    return "+".join(normalize_rule_ids(rule_ids))


def rule_key_to_ids(rule_key: str) -> tuple[str, ...]:
    """Parse a rule key string into a normalized tuple of rule IDs."""
    if not isinstance(rule_key, str) or not rule_key.strip():
        raise ValueError("rule_key must be a non-empty string.")
    return normalize_rule_ids(rule_key)


def encode_rule_mask(rule_ids: Iterable[str] | str) -> np.ndarray:
    """Encode active rules as a uint8[5] binary vector aligned with RULE_ORDER."""
    normalized = set(normalize_rule_ids(rule_ids))
    return np.array(
        [1 if rule_id in normalized else 0 for rule_id in RULE_ORDER],
        dtype=np.uint8,
    )


def decode_rule_mask(mask: np.ndarray | Sequence[int] | int) -> tuple[str, ...]:
    """Decode a uint8[5] rule mask or integer bitmask back into canonical rule IDs."""
    if isinstance(mask, (int, np.integer)):
        mask_int = int(mask)
        if mask_int < 0 or mask_int >= (1 << len(RULE_ORDER)):
            raise ValueError(f"Rule bitmask integer out of range: {mask_int}")
        active = [
            rule_id for idx, rule_id in enumerate(RULE_ORDER) if (mask_int >> idx) & 1
        ]
        return normalize_rule_ids(active)

    arr = np.asarray(mask)
    if arr.shape != (len(RULE_ORDER),):
        raise ValueError(
            f"Expected rule mask of shape ({len(RULE_ORDER)},), got {arr.shape}."
        )
    active = [
        rule_id for idx, rule_id in enumerate(RULE_ORDER) if int(arr[idx]) != 0
    ]
    return normalize_rule_ids(active)


@dataclass(frozen=True)
class CompiledRules:
    """Precomputed peer graph, houses, bitmasks, and 9x81x81 diffusion edge tensor."""

    rule_ids: tuple[str, ...]
    rule_key: str
    rule_mask: np.ndarray
    rule_mask_int: int
    peers: tuple[tuple[int, ...], ...]
    peer_bitmasks: tuple[int, ...]
    houses: tuple[tuple[int, ...], ...]
    cell_to_houses: tuple[tuple[int, ...], ...]
    edge_tensor: np.ndarray
    active_edge_count: int


@lru_cache(maxsize=64)
def _compile_cached(normalized: tuple[str, ...]) -> CompiledRules:
    active = set(normalized)
    rule_mask = encode_rule_mask(normalized)
    rule_mask.setflags(write=False)

    rule_mask_int = 0
    for idx, bit in enumerate(rule_mask):
        if int(bit):
            rule_mask_int |= 1 << idx

    edge_tensor = np.zeros((len(EDGE_CHANNEL_NAMES), 81, 81), dtype=np.uint8)
    peer_sets: list[set[int]] = [set() for _ in range(81)]

    # Channel 0: self
    for i in range(81):
        edge_tensor[0, i, i] = 1

    # Classic houses: 9 rows, 9 cols, 9 boxes
    houses_list: list[tuple[int, ...]] = []
    for r in range(9):
        houses_list.append(tuple(r * 9 + c for c in range(9)))
    for c in range(9):
        houses_list.append(tuple(r * 9 + c for r in range(9)))
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            houses_list.append(
                tuple((br + dr) * 9 + (bc + dc) for dr in range(3) for dc in range(3))
            )

    if "diagonal" in active:
        houses_list.append(MAIN_DIAGONAL)
        houses_list.append(ANTI_DIAGONAL)

    if "hyper" in active:
        houses_list.extend(HYPER_WINDOWS)

    # Precompute hyper window membership per cell
    cell_hyper_window: list[int] = [-1] * 81
    for win_idx, window in enumerate(HYPER_WINDOWS):
        for cell in window:
            cell_hyper_window[cell] = win_idx

    for i in range(81):
        r1, c1 = divmod(i, 9)
        b1 = (r1 // 3) * 3 + (c1 // 3)
        for j in range(i + 1, 81):
            r2, c2 = divmod(j, 9)
            b2 = (r2 // 3) * 3 + (c2 // 3)
            dr = abs(r1 - r2)
            dc = abs(c1 - c2)
            linked = False

            if r1 == r2:
                edge_tensor[1, i, j] = edge_tensor[1, j, i] = 1
                linked = True
            if c1 == c2:
                edge_tensor[2, i, j] = edge_tensor[2, j, i] = 1
                linked = True
            if b1 == b2:
                edge_tensor[3, i, j] = edge_tensor[3, j, i] = 1
                linked = True

            if "diagonal" in active:
                if r1 == c1 and r2 == c2:
                    edge_tensor[4, i, j] = edge_tensor[4, j, i] = 1
                    linked = True
                if r1 + c1 == 8 and r2 + c2 == 8:
                    edge_tensor[5, i, j] = edge_tensor[5, j, i] = 1
                    linked = True

            if (
                "hyper" in active
                and cell_hyper_window[i] != -1
                and cell_hyper_window[i] == cell_hyper_window[j]
            ):
                edge_tensor[6, i, j] = edge_tensor[6, j, i] = 1
                linked = True

            if "anti_king" in active and max(dr, dc) == 1:
                edge_tensor[7, i, j] = edge_tensor[7, j, i] = 1
                linked = True

            if "anti_knight" in active and ((dr == 1 and dc == 2) or (dr == 2 and dc == 1)):
                edge_tensor[8, i, j] = edge_tensor[8, j, i] = 1
                linked = True

            if linked:
                peer_sets[i].add(j)
                peer_sets[j].add(i)

    edge_tensor.setflags(write=False)

    peers = tuple(tuple(sorted(ps)) for ps in peer_sets)
    peer_bitmasks = tuple(
        sum(1 << p for p in ps) for ps in peers
    )
    houses = tuple(houses_list)

    c2h_lists: list[list[int]] = [[] for _ in range(81)]
    for h_idx, house in enumerate(houses):
        for cell in house:
            c2h_lists[cell].append(h_idx)
    cell_to_houses = tuple(tuple(h_list) for h_list in c2h_lists)

    active_edge_count = sum(len(ps) for ps in peers) // 2

    return CompiledRules(
        rule_ids=normalized,
        rule_key="+".join(normalized),
        rule_mask=rule_mask,
        rule_mask_int=rule_mask_int,
        peers=peers,
        peer_bitmasks=peer_bitmasks,
        houses=houses,
        cell_to_houses=cell_to_houses,
        edge_tensor=edge_tensor,
        active_edge_count=active_edge_count,
    )


def compile_rule_graph(rule_ids: Iterable[str] | str) -> CompiledRules:
    """Compile a rule combination into cached peer structures and diffusion edge tensors."""
    return _compile_cached(normalize_rule_ids(rule_ids))
