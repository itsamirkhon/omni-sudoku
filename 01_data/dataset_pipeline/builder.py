"""Anti-leakage GroupSplit dataset builder with audit reporting and dual persistence."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rules.prompts import render_rule_prompt
from rules.registry import (
    DEFAULT_RULE_FAMILIES,
    OOD_RULE_COMBO,
    compile_rule_graph,
    rule_ids_to_key,
    rule_key_to_ids,
)
from solver_generator.board import (
    DIFFICULTY_ORDER,
    DIFFICULTY_TO_ID,
    apply_rule_preserving_symmetry,
)

from dataset_pipeline.sources import (
    RawPuzzleItem,
    generate_rule_family_puzzles,
    load_hf_sudoku_extreme,
)
from dataset_pipeline.storage import PuzzleRecord, default_artifacts_dir, write_dataset_artifacts


def _default_quick_variants() -> dict[str, int]:
    return {
        "classic+diagonal": 180,
        "classic+anti_king": 180,
        "classic+anti_knight": 180,
        "classic+hyper": 180,
    }


def _default_full_variants() -> dict[str, int]:
    return {
        "classic+diagonal": 10_000,
        "classic+anti_king": 10_000,
        "classic+anti_knight": 10_000,
        "classic+hyper": 10_000,
    }


@dataclass(frozen=True)
class BuildConfig:
    """Configuration controlling dataset size, sources, split ratios, and augmentation."""

    profile: str = "quick"
    seed: int = 42
    use_hf_classic: bool = False
    classic_count: int = 200
    variant_counts: dict[str, int] = field(default_factory=_default_quick_variants)
    ood_count: int = 80
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    augment_train_symmetries: int = 0
    max_attempts: int = 6

    def validate(self) -> None:
        if self.classic_count < 0 or self.ood_count < 0:
            raise ValueError("Puzzle counts must be non-negative.")
        for rk, cnt in self.variant_counts.items():
            rule_key_to_ids(rk)
            if cnt < 0:
                raise ValueError(f"Variant count for {rk!r} must be non-negative.")
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        min_ratio = min(self.train_ratio, self.val_ratio, self.test_ratio)
        if abs(ratio_sum - 1.0) > 1e-6 or min_ratio <= 0:
            raise ValueError("train_ratio, val_ratio, test_ratio must be > 0 and sum to 1.0.")
        if self.augment_train_symmetries < 0:
            raise ValueError("augment_train_symmetries must be >= 0.")


PROFILE_CONFIGS: dict[str, BuildConfig] = {
    "quick": BuildConfig(
        profile="quick",
        seed=42,
        use_hf_classic=False,
        classic_count=200,
        variant_counts=_default_quick_variants(),
        ood_count=80,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        augment_train_symmetries=0,
        max_attempts=5,
    ),
    "full": BuildConfig(
        profile="full",
        seed=42,
        use_hf_classic=True,
        classic_count=60_000,
        variant_counts=_default_full_variants(),
        ood_count=5_000,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        augment_train_symmetries=0,
        max_attempts=6,
    ),
}

_RULE_PREFIX: dict[str, str] = {
    "classic": "cls",
    "classic+diagonal": "diag",
    "classic+anti_king": "king",
    "classic+anti_knight": "knight",
    "classic+hyper": "hyper",
    rule_ids_to_key(OOD_RULE_COMBO): "ood",
}


def _assign_group_splits(
    in_dist_items: list[RawPuzzleItem],
    ood_items: list[RawPuzzleItem],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> list[tuple[str, bool, RawPuzzleItem]]:
    """Assign splits strictly grouped by `solution_canonical_hash` with OOD isolated in `test`."""
    ood_hashes = {item.solution_canonical_hash for item in ood_items}
    assigned: list[tuple[str, bool, RawPuzzleItem]] = [
        ("test", True, item) for item in ood_items
    ]

    # Group all in-distribution puzzles by canonical solution hash across ALL rules.
    groups_by_hash: dict[str, list[RawPuzzleItem]] = defaultdict(list)
    for item in in_dist_items:
        if item.solution_canonical_hash in ood_hashes:
            # Keep same canonical solution strictly in test to guarantee 0% cross-split overlap
            assigned.append(("test", False, item))
        else:
            groups_by_hash[item.solution_canonical_hash].append(item)

    # Stratify hash groups by primary rule_key so every in-distribution rule gets train/val/test
    buckets_by_rule: dict[str, list[str]] = defaultdict(list)
    for sol_hash, group_items in groups_by_hash.items():
        primary_rule = min(item.rule_key for item in group_items)
        buckets_by_rule[primary_rule].append(sol_hash)

    rng = random.Random(seed + 997)
    for rule_key in sorted(buckets_by_rule.keys()):
        hashes = sorted(buckets_by_rule[rule_key])
        rng.shuffle(hashes)
        n = len(hashes)
        if n == 0:
            continue

        if n >= 3:
            n_val = max(1, round(n * val_ratio))
            n_test = max(1, round(n * (1.0 - train_ratio - val_ratio)))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1
            n_train = n - n_val - n_test
        elif n == 2:
            n_train, n_val, n_test = 1, 0, 1
        else:
            n_train, n_val, n_test = 1, 0, 0

        split_slices = (
            ("train", hashes[:n_train]),
            ("val", hashes[n_train : n_train + n_val]),
            ("test", hashes[n_train + n_val :]),
        )
        for split_name, split_hashes in split_slices:
            for sol_hash in split_hashes:
                for item in groups_by_hash[sol_hash]:
                    assigned.append((split_name, False, item))

    return assigned


def _make_record(
    puzzle_id: str,
    split: str,
    is_ood: bool,
    item: RawPuzzleItem,
    prompt_cache: dict[tuple[str, ...], str],
) -> PuzzleRecord:
    compiled = compile_rule_graph(item.rule_ids)
    prompt = prompt_cache.setdefault(compiled.rule_ids, render_rule_prompt(compiled.rule_ids))
    return PuzzleRecord(
        id=puzzle_id,
        split=split,
        puzzle=item.puzzle,
        solution=item.solution,
        rule_ids=compiled.rule_ids,
        rule_key=compiled.rule_key,
        rule_mask=tuple(int(v) for v in compiled.rule_mask.tolist()),
        rule_mask_int=compiled.rule_mask_int,
        is_ood_rules=is_ood,
        difficulty=item.difficulty,
        difficulty_id=DIFFICULTY_TO_ID[item.difficulty],
        difficulty_score=item.difficulty_score,
        num_clues=item.num_clues,
        solve_nodes=item.solve_nodes,
        backtracks=item.solve_backtracks,
        naked_singles=item.naked_singles,
        hidden_singles=item.hidden_singles,
        solved_by_logic_only=item.solved_by_logic_only,
        source=item.source,
        solution_canonical_hash=item.solution_canonical_hash,
        rule_prompt=prompt,
    )


def _compute_audit_report(
    records: list[PuzzleRecord],
    config: BuildConfig,
) -> dict[str, Any]:
    split_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_records: dict[str, list[PuzzleRecord]] = {"train": [], "val": [], "test": []}
    by_rule_counts: dict[str, dict[str, Any]] = {}
    by_difficulty: Counter[str] = Counter()
    by_rule_and_diff: dict[str, Counter[str]] = defaultdict(Counter)
    clue_hist: Counter[int] = Counter()
    solution_digits: Counter[str] = Counter()
    clue_digits: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    ood_in_train_or_val = 0

    for rec in records:
        split_records[rec.split].append(rec)
        split_hashes[rec.split].add(rec.solution_canonical_hash)
        if rec.is_ood_rules and rec.split != "test":
            ood_in_train_or_val += 1

        rule_entry = by_rule_counts.setdefault(
            rec.rule_key,
            {"count": 0, "train": 0, "val": 0, "test": 0, "is_ood_rules": rec.is_ood_rules},
        )
        rule_entry["count"] += 1
        rule_entry[rec.split] += 1
        rule_entry["is_ood_rules"] = rule_entry["is_ood_rules"] or rec.is_ood_rules

        by_difficulty[rec.difficulty] += 1
        by_rule_and_diff[rec.rule_key][rec.difficulty] += 1
        clue_hist[rec.num_clues] += 1
        sources[rec.source] += 1

        for ch in rec.solution:
            solution_digits[ch] += 1
        for ch in rec.puzzle:
            if ch != "0":
                clue_digits[ch] += 1

    train_val_overlap = len(split_hashes["train"] & split_hashes["val"])
    train_test_overlap = len(split_hashes["train"] & split_hashes["test"])
    val_test_overlap = len(split_hashes["val"] & split_hashes["test"])
    total_overlap = train_val_overlap + train_test_overlap + val_test_overlap
    unique_total = len(split_hashes["train"] | split_hashes["val"] | split_hashes["test"])
    leakage_rate = (total_overlap / unique_total) if unique_total > 0 else 0.0

    splits_summary: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val", "test"):
        recs = split_records[split_name]
        mean_clues = round(sum(r.num_clues for r in recs) / len(recs), 2) if recs else 0.0
        splits_summary[split_name] = {
            "count": len(recs),
            "unique_solutions": len(split_hashes[split_name]),
            "ood_count": sum(1 for r in recs if r.is_ood_rules),
            "mean_clues": mean_clues,
        }

    ordered_rules = [rule_ids_to_key(f) for f in DEFAULT_RULE_FAMILIES]
    ood_key = rule_ids_to_key(OOD_RULE_COMBO)
    if ood_key not in ordered_rules:
        ordered_rules.append(ood_key)
    for rk in sorted(by_rule_counts):
        if rk not in ordered_rules:
            ordered_rules.append(rk)

    by_rule_ordered = {
        rk: by_rule_counts[rk] for rk in ordered_rules if rk in by_rule_counts
    }
    by_difficulty_ordered = {
        diff: int(by_difficulty.get(diff, 0)) for diff in DIFFICULTY_ORDER
    }

    return {
        "profile": config.profile,
        "seed": config.seed,
        "created_at": datetime.now(UTC).isoformat(),
        "total_puzzles": len(records),
        "unique_solution_hashes": unique_total,
        "ood_puzzles": sum(1 for r in records if r.is_ood_rules),
        "leakage_overlap_count": total_overlap,
        "leakage": {
            "train_val_overlap": train_val_overlap,
            "train_test_overlap": train_test_overlap,
            "val_test_overlap": val_test_overlap,
            "total_overlap": total_overlap,
            "leakage_rate": round(leakage_rate, 6),
            "ood_in_train_or_val": ood_in_train_or_val,
            "passed": total_overlap == 0 and ood_in_train_or_val == 0,
        },
        "splits": splits_summary,
        "by_rule": by_rule_ordered,
        "by_difficulty": by_difficulty_ordered,
        "by_rule_and_difficulty": {
            rk: {diff: int(by_rule_and_diff[rk].get(diff, 0)) for diff in DIFFICULTY_ORDER}
            for rk in by_rule_ordered
        },
        "clue_histogram": {str(k): int(v) for k, v in sorted(clue_hist.items())},
        "digit_balance": {str(d): int(clue_digits.get(str(d), 0)) for d in range(1, 10)},
        "solution_digit_balance": {
            str(d): int(solution_digits.get(str(d), 0)) for d in range(1, 10)
        },
        "sources": dict(sorted(sources.items())),
    }


def build_dataset(
    config: BuildConfig,
    output_dir: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Build multi-variant Sudoku dataset with strict anti-leakage GroupSplit and dual storage."""
    config.validate()

    in_dist_items: list[RawPuzzleItem] = []
    seed_cursor = config.seed

    # 1. Classic Sudoku puzzles (HF `sapientinc/sudoku-extreme` in full profile, generator in quick)
    if config.classic_count > 0:
        if config.use_hf_classic:
            classic_items = load_hf_sudoku_extreme(
                target_count=config.classic_count,
                seed=seed_cursor,
            )
        else:
            classic_items = generate_rule_family_puzzles(
                ("classic",),
                count=config.classic_count,
                seed=seed_cursor,
                max_attempts=config.max_attempts,
            )
        in_dist_items.extend(classic_items)
        seed_cursor += 10_007

    # 2. Single-variant rule families (diagonal, anti_king, anti_knight, hyper)
    for rule_key, count in config.variant_counts.items():
        if count <= 0:
            continue
        norm_rules = rule_key_to_ids(rule_key)
        variant_items = generate_rule_family_puzzles(
            norm_rules,
            count=count,
            seed=seed_cursor,
            max_attempts=config.max_attempts,
        )
        in_dist_items.extend(variant_items)
        seed_cursor += 10_007

    # 3. OOD rule composition (`classic+diagonal+anti_king`) — strictly held out in `test`
    ood_items = generate_rule_family_puzzles(
        OOD_RULE_COMBO,
        count=config.ood_count,
        seed=seed_cursor,
        max_attempts=config.max_attempts,
    )

    # 4. Anti-leakage GroupSplit by D4 x S9 canonical solution hash
    assigned = _assign_group_splits(
        in_dist_items=in_dist_items,
        ood_items=ood_items,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        seed=config.seed,
    )

    # 5. Optional intra-train symmetry augmentation (strictly train-only; preserves hash)
    if config.augment_train_symmetries > 0:
        aug_rng = random.Random(config.seed + 55_555)
        extra_train: list[tuple[str, bool, RawPuzzleItem]] = []
        seen_train_puzzles = {item.puzzle for split, _, item in assigned if split == "train"}
        for split, is_ood, item in assigned:
            if split != "train":
                continue
            for _ in range(config.augment_train_symmetries):
                aug_puz, aug_sol = apply_rule_preserving_symmetry(
                    item.puzzle,
                    item.solution,
                    item.rule_ids,
                    rng=aug_rng,
                )
                if aug_puz in seen_train_puzzles:
                    continue
                seen_train_puzzles.add(aug_puz)
                extra_train.append(
                    (
                        "train",
                        is_ood,
                        RawPuzzleItem(
                            puzzle=aug_puz,
                            solution=aug_sol,
                            rule_ids=item.rule_ids,
                            rule_key=item.rule_key,
                            difficulty=item.difficulty,
                            difficulty_score=item.difficulty_score,
                            num_clues=item.num_clues,
                            solution_canonical_hash=item.solution_canonical_hash,
                            solve_nodes=item.solve_nodes,
                            solve_backtracks=item.solve_backtracks,
                            naked_singles=item.naked_singles,
                            hidden_singles=item.hidden_singles,
                            solved_by_logic_only=item.solved_by_logic_only,
                            source=f"{item.source}:sym_aug",
                        ),
                    )
                )
        assigned.extend(extra_train)

    # 6. Assign deterministic IDs and materialize PuzzleRecord objects
    counters: Counter[str] = Counter()
    prompt_cache: dict[tuple[str, ...], str] = {}
    records: list[PuzzleRecord] = []

    # Sort deterministically before ID assignment
    assigned.sort(key=lambda t: (t[0], t[2].rule_key, t[2].solution_canonical_hash, t[2].puzzle))
    for split, is_ood, item in assigned:
        prefix = _RULE_PREFIX.get(item.rule_key, "var")
        counters[prefix] += 1
        puzzle_id = f"{prefix}_{counters[prefix]:06d}"
        records.append(_make_record(puzzle_id, split, is_ood, item, prompt_cache))

    report = _compute_audit_report(records, config)
    if not report["leakage"]["passed"]:
        raise RuntimeError(f"Anti-leakage verification failed: {report['leakage']}")

    out_dir = Path(output_dir) if output_dir is not None else default_artifacts_dir()
    paths = write_dataset_artifacts(records, report, output_dir=out_dir)
    return report, paths
