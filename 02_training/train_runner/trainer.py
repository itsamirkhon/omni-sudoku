"""Training loop, EMA, AMP, checkpoint resume, validation, and SDIF export."""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from backbone.config import DiTConfig, make_config
from backbone.model import SudokuDiT
from continuous_ddpm.diffusion import continuous_ddpm_loss, sample_ddim
from export_sdif.exporter import export_model_to_sdif, export_parity_fixture
from masked_diffusion.diffusion import masked_diffusion_loss, sample_masked
from rules.registry import decode_rule_mask
from rules.validator import check_clues_preserved, is_valid_solution
from solver_generator.board import _D4_MAPS, array_to_grid

from train_runner.dataset import SudokuNPZDataset

ModelType = Literal["masked", "continuous"]
ModelSize = Literal["tiny", "base"]
AmpMode = Literal["auto", "bf16", "fp16", "none"]


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for training either Masked-DiT or Continuous-DDPM Sudoku models."""

    model_type: ModelType = "masked"
    model_size: ModelSize = "base"
    data_dir: Path = Path("01_data/artifacts")
    out_dir: Path = Path("02_training/artifacts/run")
    epochs: int = 60
    batch_size: int = 512
    lr: float = 3e-4
    min_lr_ratio: float = 0.01
    weight_decay: float = 0.01
    warmup_epochs: int = 3
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    amp: AmpMode = "auto"
    augment: bool = True
    val_every: int = 2
    val_eval_samples: int = 128
    val_steps: int = 32
    val_strategy: str = "margin"
    save_every: int = 5
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    resume: Path | None = None

    def to_serializable(self) -> dict[str, Any]:
        raw = asdict(self)
        for key in ("data_dir", "out_dir", "resume"):
            if raw[key] is not None:
                raw[key] = str(raw[key])
        return raw


PRESETS: dict[str, TrainConfig] = {
    "smoke": TrainConfig(
        model_size="tiny",
        epochs=2,
        batch_size=32,
        lr=1e-3,
        weight_decay=0.01,
        warmup_epochs=0,
        val_every=1,
        val_eval_samples=16,
        val_steps=8,
        save_every=1,
        ema_decay=0.99,
        amp="none",
    ),
    "colab-l4": TrainConfig(
        model_size="base",
        epochs=60,
        batch_size=512,
        lr=3e-4,
        weight_decay=0.01,
        warmup_epochs=3,
        val_every=2,
        val_eval_samples=128,
        val_steps=32,
        save_every=5,
        ema_decay=0.999,
        amp="auto",
    ),
}


class ModelEMA:
    """Exponential moving average of model weights kept in fp32 for clean SDIF export."""

    def __init__(self, model: SudokuDiT, decay: float = 0.999) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {decay}.")
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for param in self.shadow.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: SudokuDiT, step: int) -> None:
        eff_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        one_minus = 1.0 - eff_decay
        for s_param, m_param in zip(
            self.shadow.parameters(), model.parameters(), strict=True
        ):
            s_param.mul_(eff_decay).add_(m_param.detach().float(), alpha=one_minus)
        for s_buf, m_buf in zip(self.shadow.buffers(), model.buffers(), strict=True):
            s_buf.copy_(m_buf)

    def state_dict(self) -> dict[str, Any]:
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.shadow.load_state_dict(state_dict)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _resolve_amp(amp_mode: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Return `(autocast_dtype, use_grad_scaler)` for the target device."""
    if amp_mode not in ("auto", "bf16", "fp16", "none"):
        raise ValueError(f"Unsupported amp mode {amp_mode!r}.")
    if device.type != "cuda" or amp_mode == "none":
        return None, False
    if amp_mode == "bf16":
        return torch.bfloat16, False
    if amp_mode == "fp16":
        return torch.float16, True
    # auto: bf16 on L4/A100/Ampere+, fp16 on T4/Volta
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def _build_optimizer(model: SudokuDiT, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name or "pos_emb" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_steps))
    warmup = max(0, min(int(warmup_steps), total))

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        denom = max(1, total - warmup)
        progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _save_torch_atomic(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, suffix=".tmp.pt")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _export_ema_artifacts(ema_model: SudokuDiT, out_dir: Path, seed: int) -> tuple[Path, Path]:
    """Export EMA weights in float32 on CPU to `best.sdif` and `parity_fixture.json`."""
    cpu_model = copy.deepcopy(ema_model).to(device="cpu", dtype=torch.float32).eval()
    sdif_path = export_model_to_sdif(cpu_model, out_dir / "best.sdif")
    parity_path = export_parity_fixture(cpu_model, out_dir / "parity_fixture.json", seed=seed)
    return sdif_path, parity_path


def _augment_batch_tensor(
    puzzles: torch.Tensor,
    solutions: torch.Tensor,
    d4_maps: torch.Tensor,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized on-device D4 x S9 symmetry augmentation for a batch of [B, 81] grids."""
    bsz = puzzles.shape[0]
    device = puzzles.device
    d4_idx = torch.randint(0, d4_maps.shape[0], (bsz,), device=device, generator=generator)
    cell_idx = d4_maps[d4_idx]  # [B, 81]
    p_geo = torch.gather(puzzles, 1, cell_idx)
    s_geo = torch.gather(solutions, 1, cell_idx)

    perm = torch.rand((bsz, 9), device=device, generator=generator).argsort(dim=1) + 1
    lut = torch.zeros((bsz, 10), dtype=torch.long, device=device)
    lut[:, 1:] = perm
    return torch.gather(lut, 1, p_geo), torch.gather(lut, 1, s_geo)


def _select_eval_indices(dataset_len: int, max_samples: int) -> list[int]:
    if dataset_len <= 0 or max_samples <= 0:
        return []
    if max_samples >= dataset_len:
        return list(range(dataset_len))
    return [int(i) for i in np.linspace(0, dataset_len - 1, num=max_samples, dtype=np.int64)]


@torch.no_grad()
def evaluate_model(
    model: SudokuDiT,
    val_dataset: SudokuNPZDataset,
    *,
    device: torch.device,
    max_samples: int = 128,
    steps: int = 32,
    batch_size: int = 128,
    strategy: str = "margin",
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate a diffusion model on validation puzzles using exact rule validation."""
    indices = _select_eval_indices(len(val_dataset), max_samples)
    if not indices:
        return {
            "val_samples": 0.0,
            "val_exact_solve": 0.0,
            "val_cell_acc": 0.0,
            "val_clue_preserved": 0.0,
        }

    was_training = model.training
    model.eval()

    puzzles_all = val_dataset.puzzles[indices].to(dtype=torch.long)
    solutions_all = val_dataset.solutions[indices].to(dtype=torch.long)
    rule_masks_all = val_dataset.rule_masks[indices].to(dtype=torch.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    exact_solved = 0
    clue_ok_count = 0
    total_blanks = 0
    correct_blanks = 0
    step_bs = max(1, int(batch_size))

    try:
        for start in range(0, len(indices), step_bs):
            p_batch = puzzles_all[start : start + step_bs].to(device)
            s_batch = solutions_all[start : start + step_bs]
            rm_batch = rule_masks_all[start : start + step_bs].to(device)

            if model.config.model_type == "masked":
                preds, _ = sample_masked(
                    model,
                    p_batch,
                    rm_batch,
                    steps=steps,
                    strategy=strategy,
                    temperature=0.0,
                    constraint_guidance=False,
                    generator=gen,
                )
            else:
                preds, _ = sample_ddim(
                    model,
                    p_batch,
                    rm_batch,
                    steps=steps,
                    eta=0.0,
                    generator=gen,
                )

            preds_np = preds.cpu().numpy()
            p_np = p_batch.cpu().numpy()
            s_np = s_batch.numpy()
            rm_np = rm_batch.cpu().numpy().astype(np.uint8)

            for i in range(preds_np.shape[0]):
                puz_str = array_to_grid(p_np[i])
                pred_str = array_to_grid(preds_np[i])
                rule_ids = decode_rule_mask(rm_np[i])

                preserved, _ = check_clues_preserved(puz_str, pred_str)
                if preserved:
                    clue_ok_count += 1
                if is_valid_solution(pred_str, rule_ids, puzzle=puz_str):
                    exact_solved += 1

                blanks = p_np[i] == 0
                n_blanks = int(blanks.sum())
                total_blanks += n_blanks
                if n_blanks > 0:
                    correct_blanks += int((preds_np[i][blanks] == s_np[i][blanks]).sum())
    finally:
        if was_training:
            model.train()

    n_eval = len(indices)
    return {
        "val_samples": float(n_eval),
        "val_exact_solve": exact_solved / n_eval,
        "val_cell_acc": (correct_blanks / total_blanks) if total_blanks > 0 else 0.0,
        "val_clue_preserved": clue_ok_count / n_eval,
    }


def train_model(config: TrainConfig) -> dict[str, Any]:
    """Train a Masked-DiT or Continuous-DDPM model with EMA, checkpointing, and SDIF export."""
    if config.model_type not in ("masked", "continuous"):
        raise ValueError(f"Unsupported model_type {config.model_type!r}.")
    if config.epochs < 0:
        raise ValueError(f"epochs must be >= 0, got {config.epochs}.")
    if config.batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {config.batch_size}.")

    _seed_everything(config.seed)
    device = _resolve_device(config.device)
    amp_dtype, use_scaler = _resolve_amp(config.amp, device)

    data_dir = Path(config.data_dir).expanduser().resolve()
    out_dir = Path(config.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = SudokuNPZDataset(data_dir / "train.npz", augment=False)
    val_dataset = SudokuNPZDataset(data_dir / "val.npz", augment=False)
    if len(train_dataset) == 0:
        raise ValueError(f"Training dataset at {data_dir / 'train.npz'} is empty.")

    # Keep the entire compact uint8 dataset (~8-9 MB for 100k puzzles) resident on `device`
    # so training never stalls on single-process Python DataLoader overhead.
    train_puzzles = train_dataset.puzzles.to(device=device, non_blocking=True)
    train_solutions = train_dataset.solutions.to(device=device, non_blocking=True)
    train_rule_masks = train_dataset.rule_masks.to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    d4_maps_dev = torch.tensor(_D4_MAPS, dtype=torch.long, device=device)
    n_train = int(train_puzzles.shape[0])

    model_cfg = make_config(config.model_type, config.model_size)
    model = SudokuDiT(model_cfg).to(device)
    ema = ModelEMA(model, decay=config.ema_decay)
    optimizer = _build_optimizer(model, lr=config.lr, weight_decay=config.weight_decay)

    steps_per_epoch = max(1, math.ceil(n_train / config.batch_size))
    total_steps = max(1, config.epochs * steps_per_epoch)
    warmup_steps = config.warmup_epochs * steps_per_epoch
    scheduler = _build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=config.min_lr_ratio,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    start_epoch = 1
    global_step = 0
    best_score: tuple[float, float] = (-1.0, -1.0)

    if config.resume is not None:
        resume_path = Path(config.resume).expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        ckpt_cfg = DiTConfig(**ckpt["model_config"])
        if ckpt_cfg != model.config:
            raise ValueError(
                f"Checkpoint model_config {ckpt_cfg} does not match requested {model.config}."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        prev_epochs = int(ckpt.get("train_config", {}).get("epochs", config.epochs))
        if config.epochs > prev_epochs:
            # Extending total epochs on resume: re-sync cosine schedule to the new horizon.
            for _ in range(global_step):
                scheduler.step()
        elif "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_scaler and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        saved_best = ckpt.get("best_score")
        if isinstance(saved_best, (list, tuple)) and len(saved_best) == 2:
            best_score = (float(saved_best[0]), float(saved_best[1]))

    metrics_path = out_dir / "metrics.jsonl"
    if config.resume is None and metrics_path.exists():
        metrics_path.unlink()

    loss_fn = (
        masked_diffusion_loss if config.model_type == "masked" else continuous_ddpm_loss
    )
    train_gen = torch.Generator(device=device)
    train_gen.manual_seed(config.seed + global_step)

    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"
    sdif_path = out_dir / "best.sdif"
    parity_path = out_dir / "parity_fixture.json"
    history: list[dict[str, Any]] = []
    save_every = max(1, int(config.save_every))

    for epoch in range(start_epoch, config.epochs + 1):
        epoch_t0 = time.perf_counter()
        model.train()

        perm = torch.randperm(n_train, device=device, generator=train_gen)
        running_sums: dict[str, float] = {}
        num_batches = 0

        for start_idx in range(0, n_train, config.batch_size):
            batch_idx = perm[start_idx : start_idx + config.batch_size]
            puzzles = train_puzzles[batch_idx].to(dtype=torch.long)
            solutions = train_solutions[batch_idx].to(dtype=torch.long)
            rule_masks = train_rule_masks[batch_idx]
            if config.augment:
                puzzles, solutions = _augment_batch_tensor(
                    puzzles, solutions, d4_maps_dev, train_gen
                )

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else contextlib.nullcontext()
            )
            with amp_ctx:
                loss, batch_metrics = loss_fn(
                    model, puzzles, solutions, rule_masks, generator=train_gen
                )

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()

            scheduler.step()
            global_step += 1
            ema.update(model, global_step)

            for key, val in batch_metrics.items():
                running_sums[key] = running_sums.get(key, 0.0) + float(val)
            num_batches += 1

        avg_metrics = {
            f"train_{k}": v / max(1, num_batches) for k, v in running_sums.items()
        }
        current_lr = float(optimizer.param_groups[0]["lr"])

        should_eval = (
            len(val_dataset) > 0
            and (epoch % max(1, config.val_every) == 0 or epoch == config.epochs)
        )
        val_metrics: dict[str, float] = {}
        is_best = False
        if should_eval:
            val_metrics = evaluate_model(
                ema.shadow,
                val_dataset,
                device=device,
                max_samples=config.val_eval_samples,
                steps=config.val_steps,
                batch_size=min(config.batch_size, 128),
                strategy=config.val_strategy,
                seed=config.seed + 1000,
            )
            score = (val_metrics["val_exact_solve"], val_metrics["val_cell_acc"])
            if score > best_score:
                best_score = score
                is_best = True

        should_save_latest = (
            is_best or (epoch % save_every == 0) or (epoch == config.epochs)
        )
        if should_save_latest:
            ckpt_payload: dict[str, Any] = {
                "epoch": epoch,
                "global_step": global_step,
                "model_config": asdict(model.config),
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                "best_score": list(best_score),
                "train_config": config.to_serializable(),
            }
            _save_torch_atomic(ckpt_payload, latest_path)
            if is_best:
                _save_torch_atomic(ckpt_payload, best_path)
                sdif_path, parity_path = _export_ema_artifacts(
                    ema.shadow, out_dir, seed=config.seed
                )

        epoch_time = round(time.perf_counter() - epoch_t0, 3)
        record: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": current_lr,
            **avg_metrics,
            **val_metrics,
            "is_best": is_best,
            "epoch_time_s": epoch_time,
        }
        history.append(record)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        acc_key = "train_masked_acc" if config.model_type == "masked" else "train_blank_acc"
        val_str = (
            f" | val_solve={val_metrics['val_exact_solve'] * 100:.1f}%"
            f" val_cell={val_metrics['val_cell_acc'] * 100:.1f}%"
            if val_metrics
            else ""
        )
        best_mark = " *BEST*" if is_best else ""
        print(
            f"[epoch {epoch:03d}/{config.epochs:03d}] loss={avg_metrics['train_loss']:.4f} "
            f"acc={avg_metrics.get(acc_key, 0.0) * 100:.1f}%{val_str} "
            f"lr={current_lr:.2e} ({epoch_time:.2f}s){best_mark}",
            flush=True,
        )

    # Guarantee best.sdif and parity_fixture.json exist even if validation was skipped/empty.
    if not sdif_path.is_file() or not parity_path.is_file():
        sdif_path, parity_path = _export_ema_artifacts(ema.shadow, out_dir, seed=config.seed)

    return {
        "model_type": config.model_type,
        "model_size": config.model_size,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "none",
        "out_dir": str(out_dir),
        "epochs_completed": config.epochs,
        "global_step": global_step,
        "best_exact_solve": max(0.0, best_score[0]),
        "best_cell_acc": max(0.0, best_score[1]),
        "latest_checkpoint": str(latest_path),
        "best_checkpoint": str(best_path) if best_path.is_file() else str(latest_path),
        "best_sdif": str(sdif_path),
        "parity_fixture": str(parity_path),
        "metrics_path": str(metrics_path),
        "history": history,
    }
