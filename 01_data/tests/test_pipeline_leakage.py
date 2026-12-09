"""Behavioral tests for dataset pipeline, anti-leakage GroupSplit, and SQLite/NPZ sync."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
from dataset_pipeline import (
    PROFILE_CONFIGS,
    BuildConfig,
    DatasetStore,
    build_dataset,
)
from dataset_pipeline.builder import _assign_group_splits
from dataset_pipeline.sources import RawPuzzleItem
from rules import (
    DEFAULT_RULE_FAMILIES,
    OOD_RULE_COMBO,
    is_valid_solution,
    rule_ids_to_key,
)
from solver_generator import (
    apply_rule_preserving_symmetry,
    array_to_grid,
    canonical_solution_hash,
    generate_puzzle,
)


def test_profile_configs_contract() -> None:
    assert "quick" in PROFILE_CONFIGS
    assert "full" in PROFILE_CONFIGS

    quick = PROFILE_CONFIGS["quick"]
    quick_total = quick.classic_count + sum(quick.variant_counts.values()) + quick.ood_count
    assert 900 <= quick_total <= 1100
    assert quick.use_hf_classic is False

    full = PROFILE_CONFIGS["full"]
    full_total = full.classic_count + sum(full.variant_counts.values()) + full.ood_count
    assert full_total >= 100_000
    assert full.use_hf_classic is True


def test_adversarial_group_split_prevents_symmetry_leakage() -> None:
    """Two puzzles sharing D4 x S9-equivalent solutions MUST land in the same split."""
    rng = random.Random(123)
    in_dist: list[RawPuzzleItem] = []

    for i in range(8):
        gp = generate_puzzle(("classic",), rng=rng, target_difficulty="easy", max_attempts=3)
        sym_puz, sym_sol = apply_rule_preserving_symmetry(
            gp.puzzle, gp.solution, ("classic",), rng=rng
        )
        assert canonical_solution_hash(sym_sol) == gp.solution_canonical_hash
        for puz, sol, tag in ((gp.puzzle, gp.solution, "orig"), (sym_puz, sym_sol, "sym")):
            in_dist.append(
                RawPuzzleItem(
                    puzzle=puz,
                    solution=sol,
                    rule_ids=("classic",),
                    rule_key="classic",
                    difficulty=gp.difficulty,
                    difficulty_score=gp.difficulty_score,
                    num_clues=gp.clue_count,
                    solution_canonical_hash=canonical_solution_hash(sol),
                    solve_nodes=gp.solve_nodes,
                    solve_backtracks=gp.solve_backtracks,
                    naked_singles=gp.naked_singles,
                    hidden_singles=gp.hidden_singles,
                    solved_by_logic_only=gp.solved_by_logic_only,
                    source=f"test_{tag}_{i}",
                )
            )

    # Also add an OOD item sharing a hash with an in-distribution item -> both must land in test
    ood_gp = generate_puzzle(OOD_RULE_COMBO, rng=rng, target_difficulty="easy", max_attempts=4)
    ood_item = RawPuzzleItem(
        puzzle=ood_gp.puzzle,
        solution=ood_gp.solution,
        rule_ids=OOD_RULE_COMBO,
        rule_key=rule_ids_to_key(OOD_RULE_COMBO),
        difficulty=ood_gp.difficulty,
        difficulty_score=ood_gp.difficulty_score,
        num_clues=ood_gp.clue_count,
        solution_canonical_hash=ood_gp.solution_canonical_hash,
        solve_nodes=ood_gp.solve_nodes,
        solve_backtracks=ood_gp.solve_backtracks,
        naked_singles=ood_gp.naked_singles,
        hidden_singles=ood_gp.hidden_singles,
        solved_by_logic_only=ood_gp.solved_by_logic_only,
        source="ood_test",
    )
    # Cloned classic item with the exact same solution hash as the OOD puzzle
    in_dist.append(
        RawPuzzleItem(
            puzzle=ood_gp.puzzle,
            solution=ood_gp.solution,
            rule_ids=("classic",),
            rule_key="classic",
            difficulty="easy",
            difficulty_score=1.0,
            num_clues=ood_gp.clue_count,
            solution_canonical_hash=ood_gp.solution_canonical_hash,
            solve_nodes=0,
            solve_backtracks=0,
            naked_singles=1,
            hidden_singles=0,
            solved_by_logic_only=True,
            source="classic_same_hash_as_ood",
        )
    )

    assigned = _assign_group_splits(
        in_dist_items=in_dist,
        ood_items=[ood_item],
        train_ratio=0.70,
        val_ratio=0.15,
        seed=42,
    )

    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for split, is_ood, item in assigned:
        by_split[split].add(item.solution_canonical_hash)
        if is_ood:
            assert split == "test"

    assert len(by_split["train"] & by_split["val"]) == 0
    assert len(by_split["train"] & by_split["test"]) == 0
    assert len(by_split["val"] & by_split["test"]) == 0


def test_end_to_end_build_leakage_and_sqlite_npz_sync(tmp_path: Path) -> None:
    cfg = BuildConfig(
        profile="test_mini",
        seed=77,
        use_hf_classic=False,
        classic_count=12,
        variant_counts={
            "classic+diagonal": 10,
            "classic+anti_king": 10,
            "classic+anti_knight": 10,
            "classic+hyper": 10,
        },
        ood_count=8,
        augment_train_symmetries=1,
        max_attempts=4,
    )
    report, paths = build_dataset(cfg, output_dir=tmp_path)

    for key in ("sqlite", "train_npz", "val_npz", "test_npz", "report"):
        assert paths[key].is_file()

    # Leakage & OOD invariants in audit report
    assert report["leakage"]["passed"] is True
    assert report["leakage"]["total_overlap"] == 0
    assert report["leakage"]["leakage_rate"] == 0.0
    assert report["leakage"]["ood_in_train_or_val"] == 0

    expected_rule_keys = {
        *(rule_ids_to_key(f) for f in DEFAULT_RULE_FAMILIES),
        rule_ids_to_key(OOD_RULE_COMBO),
    }
    assert set(report["by_rule"].keys()) == expected_rule_keys

    # Verify JSON report matches DatasetStore report
    store = DatasetStore(paths["sqlite"])
    assert store.exists()
    disk_report = json.loads(paths["report"].read_text(encoding="utf-8"))
    assert store.get_audit_report() == disk_report

    # Verify strict 0% leakage and OOD isolation directly from SQLite records
    all_records, total = store.query_puzzles(page=1, page_size=500)
    assert total == report["total_puzzles"]
    assert len(all_records) == total

    split_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for rec in all_records:
        assert is_valid_solution(rec.solution, rec.rule_ids, rec.puzzle)
        assert canonical_solution_hash(rec.solution) == rec.solution_canonical_hash
        split_hashes[rec.split].add(rec.solution_canonical_hash)
        if rec.is_ood_rules:
            assert rec.split == "test"
            assert rec.rule_ids == OOD_RULE_COMBO

    assert len(split_hashes["train"] & split_hashes["val"]) == 0
    assert len(split_hashes["train"] & split_hashes["test"]) == 0
    assert len(split_hashes["val"] & split_hashes["test"]) == 0

    # Verify exact NPZ <-> SQLite synchronization for every split
    for split_name, npz_key in (("train", "train_npz"), ("val", "val_npz"), ("test", "test_npz")):
        split_recs, split_total = store.query_puzzles(
            split=split_name, sort_by="id", sort_dir="asc", page=1, page_size=500
        )
        assert len(split_recs) == split_total
        with np.load(paths[npz_key]) as data:
            assert data["puzzles"].shape == (split_total, 81)
            assert data["solutions"].shape == (split_total, 81)
            assert data["rule_masks"].shape == (split_total, 5)
            assert data["rule_masks"].dtype == np.uint8
            assert list(data["ids"].tolist()) == [r.id for r in split_recs]
            for idx, rec in enumerate(split_recs):
                assert array_to_grid(data["puzzles"][idx]) == rec.puzzle
                assert array_to_grid(data["solutions"][idx]) == rec.solution
                assert tuple(int(v) for v in data["rule_masks"][idx].tolist()) == rec.rule_mask
                assert int(data["rule_mask_ints"][idx]) == rec.rule_mask_int
                assert int(data["clue_counts"][idx]) == rec.num_clues
                assert bool(data["is_ood_rules"][idx]) == rec.is_ood_rules

    # Verify DatasetStore lookup, filtering, sorting, SQL-injection guard, and sampling
    first = all_records[0]
    fetched = store.get_puzzle(first.id)
    assert fetched == first
    assert fetched.puzzle_id == first.id
    assert fetched.to_dict()["puzzle_id"] == first.id

    batch_map = store.get_puzzles_by_ids([all_records[0].id, all_records[-1].id, "missing_id"])
    assert set(batch_map.keys()) == {all_records[0].id, all_records[-1].id}

    ood_recs, ood_total = store.query_puzzles(
        is_ood_rules=True, sort_by="num_clues", sort_dir="desc"
    )
    assert ood_total == cfg.ood_count
    assert all(r.is_ood_rules and r.split == "test" for r in ood_recs)

    with pytest.raises(ValueError):
        store.query_puzzles(sort_by="id; DROP TABLE puzzles")

    all_test = store.sample_for_benchmark(split="test", limit=0)
    assert len(all_test) == report["splits"]["test"]["count"]
    sampled = store.sample_for_benchmark(split="test", limit=10, stratified=True, seed=42)
    assert len(sampled) == 10
    assert len({r.id for r in sampled}) == 10
