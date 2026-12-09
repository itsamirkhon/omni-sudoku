"""Continuous one-hot DDPM loss (with self-conditioning) and DDIM sampler."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from backbone.model import SudokuDiT

_AUX_CE_SCALE = 4.0


def _rand(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if generator is None:
        return torch.rand(shape, device=device, dtype=torch.float32)
    return torch.rand(shape, device=generator.device, dtype=torch.float32, generator=generator).to(
        device=device
    )


def _randn(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if generator is None:
        return torch.randn(shape, device=device, dtype=torch.float32)
    return torch.randn(shape, device=generator.device, dtype=torch.float32, generator=generator).to(
        device=device
    )


def digits_to_onehot(digits: torch.Tensor) -> torch.Tensor:
    """Map digits [B, 81] to [-1, +1] one-hot [B, 81, 9], with 0 mapped to all 0.0."""
    if digits.ndim not in (1, 2) or digits.shape[-1] != 81:
        raise ValueError(f"Expected digits of shape [B, 81] or [81], got {tuple(digits.shape)}.")

    d = digits.to(dtype=torch.long)
    is_digit = d > 0
    oh = F.one_hot(d.clamp(min=0, max=9), num_classes=10)[..., 1:].to(dtype=torch.float32)
    return torch.where(is_digit.unsqueeze(-1), 2.0 * oh - 1.0, torch.zeros_like(oh))


def cosine_alpha_bar(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    """Continuous cosine alpha_bar(t) schedule clamped to [1e-4, 0.9999]."""
    t_clamped = t.to(dtype=torch.float32).clamp(0.0, 1.0)
    f0 = math.cos((s / (1.0 + s)) * 0.5 * math.pi) ** 2
    ft = torch.cos(((t_clamped + s) / (1.0 + s)) * (0.5 * math.pi)).square()
    return (ft / f0).clamp(min=1e-4, max=0.9999)


def continuous_ddpm_loss(
    model: SudokuDiT,
    puzzles: torch.Tensor,
    solutions: torch.Tensor,
    rule_masks: torch.Tensor,
    *,
    self_cond_prob: float = 0.5,
    aux_ce_weight: float = 0.1,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute x0-prediction MSE + optional auxiliary CE loss with self-conditioning."""
    if puzzles.ndim != 2 or puzzles.shape[1] != 81:
        raise ValueError(f"Expected puzzles of shape [B, 81], got {tuple(puzzles.shape)}.")
    if solutions.shape != puzzles.shape:
        raise ValueError(
            f"solutions shape {tuple(solutions.shape)} must match puzzles {tuple(puzzles.shape)}."
        )
    if not (0.0 <= self_cond_prob <= 1.0):
        raise ValueError(f"self_cond_prob must be in [0, 1], got {self_cond_prob}.")
    if aux_ce_weight < 0.0:
        raise ValueError(f"aux_ce_weight must be >= 0.0, got {aux_ce_weight}.")

    batch_size = puzzles.shape[0]
    device = puzzles.device

    x0 = digits_to_onehot(solutions).to(device=device)
    clue_bool = puzzles > 0
    blank_bool = ~clue_bool
    clue_mask = clue_bool.to(dtype=torch.float32).unsqueeze(-1)
    blank_mask_f = 1.0 - clue_mask

    u_t = _rand((batch_size,), device=device, generator=generator)
    t = 0.001 + 0.999 * u_t
    ab = cosine_alpha_bar(t).view(batch_size, 1, 1)

    eps = _randn(x0.shape, device=device, generator=generator)
    noisy = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps
    x_t = clue_mask * x0 + blank_mask_f * noisy

    zeros = torch.zeros_like(x_t)
    use_self_cond = (
        self_cond_prob > 0.0
        and float(_rand((1,), device=device, generator=generator).item()) < self_cond_prob
    )
    if use_self_cond:
        with torch.no_grad():
            sc_in = torch.cat([x_t, zeros, clue_mask], dim=-1)
            self_cond = model(sc_in, t, rule_masks).detach().float().clamp(-1.0, 1.0)
    else:
        self_cond = zeros

    model_in = torch.cat([x_t, self_cond, clue_mask], dim=-1)
    x0_hat = model(model_in, t, rule_masks).float()
    if x0_hat.shape != (batch_size, 81, 9):
        raise ValueError(
            f"Expected model output shape {(batch_size, 81, 9)}, got {tuple(x0_hat.shape)}."
        )

    blank_elems = (blank_mask_f.sum() * 9.0).clamp(min=1e-8)
    mse = ((x0_hat - x0).square() * blank_mask_f).sum() / blank_elems

    targets = solutions.to(device=device, dtype=torch.long) - 1
    if aux_ce_weight > 0.0:
        safe_targets = torch.where(blank_bool, targets, torch.full_like(targets, -100))
        ce = F.cross_entropy(
            (x0_hat * _AUX_CE_SCALE).reshape(-1, 9),
            safe_targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(targets)
        blank_cells = blank_bool.to(dtype=torch.float32).sum().clamp(min=1e-8)
        aux_ce = (ce * blank_bool.to(dtype=torch.float32)).sum() / blank_cells
        loss = mse + aux_ce_weight * aux_ce
    else:
        loss = mse

    with torch.no_grad():
        blank_count = int(blank_bool.sum().item())
        if blank_count > 0:
            preds = x0_hat.argmax(dim=-1)
            correct = int(((preds == targets) & blank_bool).sum().item())
            blank_acc = correct / blank_count
        else:
            blank_acc = 1.0

    return loss, {
        "loss": float(loss.detach().item()),
        "mse": float(mse.detach().item()),
        "blank_acc": float(blank_acc),
    }


def sample_ddim(
    model: SudokuDiT,
    puzzles: torch.Tensor,
    rule_masks: torch.Tensor,
    *,
    steps: int = 32,
    eta: float = 0.0,
    generator: torch.Generator | None = None,
    record_trajectory: bool = False,
) -> tuple[torch.Tensor, list[dict[str, Any]] | None]:
    """DDIM sampler for continuous one-hot Sudoku diffusion with self-conditioning."""
    if puzzles.ndim != 2 or puzzles.shape[1] != 81:
        raise ValueError(f"Expected puzzles of shape [B, 81], got {tuple(puzzles.shape)}.")
    if rule_masks.ndim != 2 or rule_masks.shape[0] != puzzles.shape[0]:
        raise ValueError(
            f"Expected rule_masks shape [B, R] matching batch {puzzles.shape[0]}, "
            f"got {tuple(rule_masks.shape)}."
        )
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    if eta < 0.0:
        raise ValueError(f"eta must be >= 0.0, got {eta}.")

    batch_size = puzzles.shape[0]
    device = puzzles.device
    clues = puzzles.to(dtype=torch.long)
    clue_bool = clues > 0
    clue_mask = clue_bool.to(dtype=torch.float32).unsqueeze(-1)
    blank_mask_f = 1.0 - clue_mask
    x0_clues = digits_to_onehot(clues).to(device=device)

    x_t = _randn((batch_size, 81, 9), device=device, generator=generator)
    x_t = clue_mask * x0_clues + blank_mask_f * x_t
    self_cond = torch.zeros_like(x_t)

    timesteps = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    trajectory: list[dict[str, Any]] | None = [] if record_trajectory else None
    x0_hat = x0_clues

    with torch.no_grad():
        for step_idx in range(steps):
            t_cur = timesteps[step_idx]
            t_next = timesteps[step_idx + 1]
            t_tensor = torch.full(
                (batch_size,), float(t_cur.item()), device=device, dtype=torch.float32
            )

            model_in = torch.cat([x_t, self_cond, clue_mask], dim=-1)
            x0_hat = model(model_in, t_tensor, rule_masks).float()
            x0_pred = x0_hat.clamp(-1.0, 1.0)
            self_cond = x0_pred

            if step_idx == steps - 1:
                x_t = clue_mask * x0_clues + blank_mask_f * x0_pred
            else:
                ab_cur = cosine_alpha_bar(t_cur)
                ab_next = cosine_alpha_bar(t_next)
                eps_hat = (x_t - torch.sqrt(ab_cur) * x0_pred) / torch.sqrt(1.0 - ab_cur)

                if eta > 0.0:
                    sigma = (
                        eta
                        * torch.sqrt(((1.0 - ab_next) / (1.0 - ab_cur)).clamp(min=0.0))
                        * torch.sqrt((1.0 - ab_cur / ab_next).clamp(min=0.0))
                    )
                    noise = _randn(x_t.shape, device=device, generator=generator)
                else:
                    sigma = torch.zeros((), device=device, dtype=torch.float32)
                    noise = None

                dir_coeff = torch.sqrt((1.0 - ab_next - sigma.square()).clamp(min=0.0))
                x_next = torch.sqrt(ab_next) * x0_pred + dir_coeff * eps_hat
                if noise is not None:
                    x_next = x_next + sigma * noise
                x_t = clue_mask * x0_clues + blank_mask_f * x_next

            if trajectory is not None:
                step_digits = torch.where(clue_bool, clues, x0_hat.argmax(dim=-1) + 1)
                probs = F.softmax(x0_hat * _AUX_CE_SCALE, dim=-1)
                conf = float(probs.max(dim=-1).values.mean().item()) if batch_size > 0 else 1.0
                ent = (
                    float((-(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)).mean().item())
                    if batch_size > 0
                    else 0.0
                )
                trajectory.append(
                    {
                        "step": step_idx + 1,
                        "t": float(t_cur.item()),
                        "grids": step_digits.detach().cpu().tolist(),
                        "confidence": conf,
                        "entropy": ent,
                    }
                )

    final_digits = torch.where(clue_bool, clues, x0_hat.argmax(dim=-1) + 1)
    return final_digits, trajectory
