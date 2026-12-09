"""Behavioral tests for masked/continuous diffusion, SudokuNPZDataset, trainer, and bridge."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from backbone.config import make_config
from backbone.model import SudokuDiT
from benchmark_core.runner import BenchmarkRunner
from benchmark_core.store import RunStore
from continuous_ddpm.diffusion import (
    continuous_ddpm_loss,
    cosine_alpha_bar,
    digits_to_onehot,
    sample_ddim,
)
from dataset_pipeline.storage import DatasetStore
from export_sdif.exporter import load_model_from_sdif
from masked_diffusion.diffusion import (
    corrupt_masked_batch,
    masked_diffusion_loss,
    sample_masked,
)
from rules.registry import decode_rule_mask
from rules.validator import is_valid_solution
from solver_generator.board import array_to_grid
from train_runner.benchmark_bridge import clear_model_cache
from train_runner.cli import main as train_cli_main
from train_runner.dataset import SudokuNPZDataset
from train_runner.trainer import PRESETS, train_model

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ARTIFACTS_DIR = REPO_ROOT / "01_data" / "artifacts"
BRIDGE_SCRIPT = REPO_ROOT / "02_training" / "train_runner" / "benchmark_bridge.py"


def _load_sample_batch(
    split: str = "val",
    n: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ds = SudokuNPZDataset(DATA_ARTIFACTS_DIR / f"{split}.npz", augment=False)
    k = min(n, len(ds))
    indices = np.linspace(0, len(ds) - 1, num=k, dtype=np.int64)
    puzzles = ds.puzzles[indices].to(dtype=torch.long)
    solutions = ds.solutions[indices].to(dtype=torch.long)
    rule_masks = ds.rule_masks[indices].to(dtype=torch.float32)
    return puzzles, solutions, rule_masks


def _write_mini_dataset(dst_dir: Path, n_train: int = 24, n_val: int = 8) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", n_train), ("val", n_val)):
        src = DATA_ARTIFACTS_DIR / f"{split}.npz"
        with np.load(src) as data:
            k = min(count, int(data["puzzles"].shape[0]))
            indices = np.linspace(0, int(data["puzzles"].shape[0]) - 1, num=k, dtype=np.int64)
            payload = {key: data[key][indices] for key in data.files}
        np.savez_compressed(dst_dir / f"{split}.npz", **payload)
    return dst_dir


def test_corrupt_masked_batch_preserves_clues_and_masks_at_least_one_blank() -> None:
    puzzles, solutions, _ = _load_sample_batch("val", n=8)
    gen = torch.Generator().manual_seed(123)
    x_t, mask_bool, t = corrupt_masked_batch(puzzles, solutions, t_min=0.02, generator=gen)

    assert x_t.shape == puzzles.shape and x_t.dtype == torch.long
    assert mask_bool.shape == puzzles.shape and mask_bool.dtype == torch.bool
    assert t.shape == (puzzles.shape[0],)
    assert bool((t >= 0.02).all() and (t <= 1.0).all())

    clues = puzzles > 0
    # Clues are never masked and stay untouched.
    assert not bool((mask_bool & clues).any())
    assert torch.equal(x_t[clues], puzzles[clues])

    # Every puzzle with blanks has >= 1 masked blank cell.
    has_blanks = (~clues).any(dim=1)
    assert bool((mask_bool.sum(dim=1)[has_blanks] >= 1).all())

    # Masked positions are set to 0 ([MASK]); unmasked blanks retain solution digits.
    assert bool((x_t[mask_bool] == 0).all())
    unmasked_blanks = (~clues) & (~mask_bool)
    assert torch.equal(x_t[unmasked_blanks], solutions[unmasked_blanks])


def test_masked_diffusion_loss_and_gradients() -> None:
    puzzles, solutions, rule_masks = _load_sample_batch("val", n=4)
    model = SudokuDiT(make_config("masked", "tiny"))
    gen = torch.Generator().manual_seed(7)

    loss, metrics = masked_diffusion_loss(model, puzzles, solutions, rule_masks, generator=gen)
    assert loss.ndim == 0 and torch.isfinite(loss) and float(loss.item()) > 0.0
    assert "loss" in metrics and "masked_acc" in metrics
    assert 0.0 <= metrics["masked_acc"] <= 1.0

    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0


@pytest.mark.parametrize("strategy", ("margin", "confidence", "entropy", "random"))
def test_sample_masked_strategies_preserve_clues(strategy: str) -> None:
    puzzles, _, rule_masks = _load_sample_batch("test", n=4)
    model = SudokuDiT(make_config("masked", "tiny")).eval()
    gen = torch.Generator().manual_seed(42)

    preds, traj = sample_masked(
        model,
        puzzles,
        rule_masks,
        steps=4,
        strategy=strategy,
        temperature=0.0,
        constraint_guidance=False,
        generator=gen,
        record_trajectory=False,
    )
    assert traj is None
    assert preds.shape == puzzles.shape and preds.dtype == torch.long
    assert bool(((preds >= 1) & (preds <= 9)).all())
    clues = puzzles > 0
    assert torch.equal(preds[clues], puzzles[clues])


def test_sample_masked_constraint_guidance_and_trajectory() -> None:
    # Include OOD rule combo from test split to exercise all edge/peer graphs.
    ds = SudokuNPZDataset(DATA_ARTIFACTS_DIR / "test.npz", augment=False)
    ood_indices = [i for i in range(len(ds)) if int(ds.is_ood_rules[i]) == 1][:2]
    id_indices = [i for i in range(len(ds)) if int(ds.is_ood_rules[i]) == 0][:2]
    chosen = id_indices + ood_indices

    puzzles = ds.puzzles[chosen].to(dtype=torch.long)
    rule_masks = ds.rule_masks[chosen].to(dtype=torch.float32)
    model = SudokuDiT(make_config("masked", "tiny")).eval()
    gen = torch.Generator().manual_seed(99)

    preds, traj = sample_masked(
        model,
        puzzles,
        rule_masks,
        steps=5,
        strategy="margin",
        constraint_guidance=True,
        generator=gen,
        record_trajectory=True,
    )
    assert preds.shape == puzzles.shape
    assert bool(((preds >= 1) & (preds <= 9)).all())
    clues = puzzles > 0
    assert torch.equal(preds[clues], puzzles[clues])

    assert traj is not None and len(traj) == 5
    for step_idx, entry in enumerate(traj, start=1):
        assert entry["step"] == step_idx
        assert 0.0 <= entry["t"] <= 1.0
        assert len(entry["grids"]) == len(chosen)
        assert len(entry["grids"][0]) == 81
        assert "confidence" in entry and "entropy" in entry


def test_continuous_helpers_loss_and_ddim_determinism() -> None:
    puzzles, solutions, rule_masks = _load_sample_batch("val", n=4)

    oh = digits_to_onehot(puzzles)
    assert oh.shape == (4, 81, 9) and oh.dtype == torch.float32
    blank_rows = oh[puzzles == 0]
    assert bool((blank_rows == 0.0).all())
    clue_pos = puzzles > 0
    clue_rows = oh[clue_pos]
    clue_digits = puzzles[clue_pos] - 1
    assert bool((clue_rows.argmax(dim=-1) == clue_digits).all())
    assert bool((clue_rows.max(dim=-1).values == 1.0).all())
    assert bool((clue_rows.min(dim=-1).values == -1.0).all())

    t_grid = torch.linspace(0.0, 1.0, steps=11)
    ab = cosine_alpha_bar(t_grid)
    assert bool(((ab >= 1e-4) & (ab <= 0.9999)).all())
    assert bool((ab[:-1] >= ab[1:]).all())

    model = SudokuDiT(make_config("continuous", "tiny"))
    gen = torch.Generator().manual_seed(11)
    loss, metrics = continuous_ddpm_loss(
        model,
        puzzles,
        solutions,
        rule_masks,
        self_cond_prob=1.0,
        aux_ce_weight=0.1,
        generator=gen,
    )
    assert loss.ndim == 0 and torch.isfinite(loss) and float(loss.item()) > 0.0
    assert {"loss", "mse", "blank_acc"} <= set(metrics.keys())
    assert 0.0 <= metrics["blank_acc"] <= 1.0

    loss.backward()
    grad_total = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad_total > 0.0

    model.eval()
    preds_a, traj_a = sample_ddim(
        model,
        puzzles,
        rule_masks,
        steps=4,
        eta=0.0,
        generator=torch.Generator().manual_seed(77),
        record_trajectory=True,
    )
    preds_b, _ = sample_ddim(
        model,
        puzzles,
        rule_masks,
        steps=4,
        eta=0.0,
        generator=torch.Generator().manual_seed(77),
        record_trajectory=False,
    )
    assert torch.equal(preds_a, preds_b)
    assert preds_a.shape == puzzles.shape and preds_a.dtype == torch.long
    assert bool(((preds_a >= 1) & (preds_a <= 9)).all())
    clues = puzzles > 0
    assert torch.equal(preds_a[clues], puzzles[clues])
    assert traj_a is not None and len(traj_a) == 4


def test_sudoku_npz_dataset_d4_s9_augmentation_preserves_all_rules() -> None:
    # test.npz covers all 5 in-distribution rule families AND OOD classic+diagonal+anti_king.
    raw_ds = SudokuNPZDataset(DATA_ARTIFACTS_DIR / "test.npz", augment=False)
    aug_ds = SudokuNPZDataset(DATA_ARTIFACTS_DIR / "test.npz", augment=True)

    # Pick representative puzzles from every distinct rule_mask present in test.npz.
    by_rule: dict[tuple[int, ...], int] = {}
    for idx in range(len(raw_ds)):
        rm_key = tuple(int(v) for v in raw_ds.rule_masks[idx].tolist())
        if rm_key not in by_rule:
            by_rule[rm_key] = idx
    assert len(by_rule) >= 5

    torch.manual_seed(2026)
    for rm_key, idx in by_rule.items():
        orig = raw_ds[idx]
        orig_blanks = int((orig["puzzles"] == 0).sum().item())
        rule_ids = decode_rule_mask(list(rm_key))

        seen_puzzles: set[str] = set()
        for _ in range(12):
            sample = aug_ds[idx]
            assert sample["puzzles"].shape == (81,) and sample["puzzles"].dtype == torch.long
            assert sample["solutions"].shape == (81,) and sample["solutions"].dtype == torch.long
            assert sample["rule_masks"].shape == (5,)
            assert sample["rule_masks"].dtype == torch.float32
            assert isinstance(sample["difficulty_id"], int)
            assert isinstance(sample["is_ood_rules"], int)

            puz_str = array_to_grid(sample["puzzles"].numpy())
            sol_str = array_to_grid(sample["solutions"].numpy())
            assert puz_str.count("0") == orig_blanks
            assert is_valid_solution(sol_str, rule_ids, puzzle=puz_str)
            seen_puzzles.add(puz_str)

        assert len(seen_puzzles) > 1, f"Augmentation produced no variation for rule_ids={rule_ids}"


@pytest.mark.parametrize("model_type", ("masked", "continuous"))
def test_end_to_end_smoke_train_resume_and_stage1_benchmark_bridge(
    model_type: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mini_data = _write_mini_dataset(tmp_path / "data", n_train=24, n_val=8)
    out_dir = tmp_path / f"run_{model_type}"

    cfg = replace(
        PRESETS["smoke"],
        model_type=model_type,
        data_dir=mini_data,
        out_dir=out_dir,
        epochs=1,
        batch_size=12,
        val_eval_samples=4,
        val_steps=4,
        device="cpu",
        amp="none",
        seed=42,
    )
    summary = train_model(cfg)

    sdif_path = Path(summary["best_sdif"])
    parity_path = Path(summary["parity_fixture"])
    latest_path = Path(summary["latest_checkpoint"])
    metrics_path = Path(summary["metrics_path"])

    assert sdif_path.is_file() and sdif_path.stat().st_size > 64
    assert parity_path.is_file()
    assert latest_path.is_file()
    assert metrics_path.is_file()

    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    assert parity["model_type"] == model_type
    assert len(parity["logits"]) == 81 and len(parity["logits"][0]) == 9

    reloaded = load_model_from_sdif(sdif_path, map_location="cpu")
    assert reloaded.config.model_type == model_type

    # Verify --resume continues cleanly to epoch 2.
    resumed_cfg = replace(cfg, epochs=2, resume=latest_path)
    resumed = train_model(resumed_cfg)
    assert resumed["epochs_completed"] == 2
    lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert json.loads(lines[-1])["epoch"] == 2

    # Run official Stage 1 BenchmarkRunner through benchmark_bridge.py using the exported .sdif!
    clear_model_cache()
    monkeypatch.setenv("SDIF_MODEL_PATH", str(sdif_path))
    monkeypatch.setenv("DIFFUSION_STEPS", "4")
    monkeypatch.setenv("DIFFUSION_DEVICE", "cpu")
    monkeypatch.setenv("MASKED_STRATEGY", "margin")
    monkeypatch.setenv("CONSTRAINT_GUIDANCE", "1")

    dataset_store = DatasetStore(DATA_ARTIFACTS_DIR / "dataset.sqlite")
    run_store = RunStore(tmp_path / f"runs_{model_type}.sqlite")
    runner = BenchmarkRunner(dataset_store, run_store)

    run = runner.run_sync(
        adapter_type="python_script",
        adapter_config={"script_path": str(BRIDGE_SCRIPT)},
        model_name=f"Smoke {model_type}",
        split="test",
        limit=6,
        batch_size=3,
    )
    assert run["status"] == "completed", f"Benchmark failed: {run.get('error')}"
    assert run["completed_tasks"] == 6
    overall = run["metrics"]["overall"]
    assert overall["parse_success_rate"] == 1.0
    assert overall["clue_preservation_rate"] == 1.0


def test_sudoku_train_cli_smoke(tmp_path: Path) -> None:
    mini_data = _write_mini_dataset(tmp_path / "cli_data", n_train=16, n_val=4)
    out_dir = tmp_path / "cli_out"
    rc = train_cli_main(
        [
            "--model",
            "masked",
            "--preset",
            "smoke",
            "--data-dir",
            str(mini_data),
            "--out-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--val-eval-samples",
            "4",
            "--val-steps",
            "4",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert (out_dir / "best.sdif").is_file()
    assert (out_dir / "parity_fixture.json").is_file()
