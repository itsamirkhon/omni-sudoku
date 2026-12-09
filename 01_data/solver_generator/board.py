"""Board utilities, candidate computation, and D4 x S9 symmetry operations."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Sequence

import numpy as np
from rules.registry import compile_rule_graph, normalize_rule_ids

DIFFICULTY_ORDER: tuple[str, ...] = ("easy", "medium", "hard", "extreme")
DIFFICULTY_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(DIFFICULTY_ORDER)}


def _build_d4_maps() -> tuple[tuple[int, ...], ...]:
    """Precompute the 8 cell-index permutations of the dihedral group D4 on a 9x9 grid."""
    transforms = (
        lambda r, c: (r, c),              # identity
        lambda r, c: (c, 8 - r),          # rot 90 CW
        lambda r, c: (8 - r, 8 - c),      # rot 180
        lambda r, c: (8 - c, r),          # rot 270 CW
        lambda r, c: (r, 8 - c),          # horizontal flip
        lambda r, c: (8 - r, c),          # vertical flip
        lambda r, c: (c, r),              # main diagonal transpose
        lambda r, c: (8 - c, 8 - r),      # anti-diagonal transpose
    )
    maps: list[tuple[int, ...]] = []
    for fn in transforms:
        mapping = []
        for r in range(9):
            for c in range(9):
                nr, nc = fn(r, c)
                mapping.append(nr * 9 + nc)
        maps.append(tuple(mapping))
    return tuple(maps)


_D4_MAPS: tuple[tuple[int, ...], ...] = _build_d4_maps()


def normalize_grid_str(grid: str) -> str:
    """Normalize whitespace and '.' blanks into a validated 81-char '0'-'9' string."""
    if not isinstance(grid, str):
        raise ValueError(f"Expected grid string, got {type(grid).__name__}.")
    cleaned = "".join(grid.split()).replace(".", "0")
    if len(cleaned) != 81 or any(ch not in "0123456789" for ch in cleaned):
        raise ValueError(
            f"Sudoku grid must be 81 digits in '0'-'9' (got length {len(cleaned)})."
        )
    return cleaned


def grid_to_array(grid: str) -> np.ndarray:
    """Convert an 81-char grid string to a uint8[81] numpy array."""
    cleaned = normalize_grid_str(grid)
    return np.fromiter((ord(ch) - 48 for ch in cleaned), dtype=np.uint8, count=81)


def array_to_grid(arr: np.ndarray | Sequence[int]) -> str:
    """Convert a length-81 (or 9x9) integer array into an 81-char grid string."""
    flat = np.asarray(arr).reshape(-1)
    if flat.size != 81:
        raise ValueError(f"Expected 81 cells, got {flat.size}.")
    if np.any((flat < 0) | (flat > 9)):
        raise ValueError("Grid values must be in range 0..9.")
    return "".join(str(int(v)) for v in flat)


def compute_candidates(
    puzzle: str,
    rule_ids: Iterable[str] | str,
) -> list[list[int]]:
    """Compute legal candidate digits (1..9) for every cell under the active rules.

    Filled cells return an empty list `[]`.
    """
    cleaned = normalize_grid_str(puzzle)
    compiled = compile_rule_graph(rule_ids)
    vals = [ord(ch) - 48 for ch in cleaned]

    result: list[list[int]] = []
    for idx in range(81):
        if vals[idx] != 0:
            result.append([])
            continue
        used_mask = 0
        for peer in compiled.peers[idx]:
            pv = vals[peer]
            if pv:
                used_mask |= 1 << (pv - 1)
        result.append([d for d in range(1, 10) if not (used_mask & (1 << (d - 1)))])
    return result


def canonical_solution_hash(solution: str) -> str:
    """Compute a SHA-256 hash invariant under the full D4 x S9 symmetry group.

    D4 = 8 dihedral symmetries of the 9x9 board; S9 = all 9! digit relabelings.
    """
    cleaned = normalize_grid_str(solution)
    if "0" in cleaned:
        raise ValueError("canonical_solution_hash requires a completely filled solution (no '0').")

    best: str | None = None
    for index_map in _D4_MAPS:
        relabel: dict[str, str] = {}
        next_digit = 1
        chars: list[str] = []
        for src_idx in index_map:
            ch = cleaned[src_idx]
            mapped = relabel.get(ch)
            if mapped is None:
                mapped = str(next_digit)
                relabel[ch] = mapped
                next_digit += 1
            chars.append(mapped)
        candidate = "".join(chars)
        if best is None or candidate < best:
            best = candidate

    assert best is not None
    return hashlib.sha256(best.encode("ascii")).hexdigest()


def apply_rule_preserving_symmetry(
    puzzle: str,
    solution: str,
    rule_ids: Iterable[str] | str,
    rng: random.Random | np.random.Generator | None = None,
) -> tuple[str, str]:
    """Apply a random D4 x S9 symmetry preserving all rules in RULE_ORDER and canonical hash."""
    normalize_rule_ids(rule_ids)
    norm_puzzle = normalize_grid_str(puzzle)
    norm_solution = normalize_grid_str(solution)

    if rng is None:
        rng = random.Random()

    digits = list("123456789")
    if isinstance(rng, np.random.Generator):
        d4_idx = int(rng.integers(0, len(_D4_MAPS)))
        perm = rng.permutation(9)
        shuffled_digits = [digits[int(i)] for i in perm]
    else:
        d4_idx = rng.randrange(len(_D4_MAPS))
        shuffled_digits = digits[:]
        rng.shuffle(shuffled_digits)

    digit_map = {"0": "0"}
    for orig, new_ch in zip("123456789", shuffled_digits, strict=True):
        digit_map[orig] = new_ch

    index_map = _D4_MAPS[d4_idx]
    new_puzzle = "".join(digit_map[norm_puzzle[src]] for src in index_map)
    new_solution = "".join(digit_map[norm_solution[src]] for src in index_map)
    return new_puzzle, new_solution
