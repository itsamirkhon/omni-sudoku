"""Absorbing-state masked diffusion corruption, loss, and cosine-schedule sampler."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from rules.registry import compile_rule_graph, decode_rule_mask

if TYPE_CHECKING:
    from backbone.model import SudokuDiT

_VALID_STRATEGIES = ("margin", "confidence", "entropy", "random")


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


def _build_peer_adjacency(rule_masks: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Build float32[B, 81, 81] peer adjacency matrix from active rule masks."""
    batch_size = rule_masks.shape[0]
    adj = torch.zeros((batch_size, 81, 81), dtype=torch.float32)
    rm_rows = rule_masks.detach().to("cpu").tolist()
    for b, rm in enumerate(rm_rows):
        compiled = compile_rule_graph(decode_rule_mask([int(round(v)) for v in rm]))
        for cell_idx, peer_indices in enumerate(compiled.peers):
            for peer_idx in peer_indices:
                adj[b, cell_idx, peer_idx] = 1.0
    return adj.to(device=device)


def corrupt_masked_batch(
    puzzles: torch.Tensor,
    solutions: torch.Tensor,
    *,
    t_min: float = 0.02,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask blank cells independently with prob t ~ U(t_min, 1.0), never masking clues."""
    if puzzles.ndim != 2 or puzzles.shape[1] != 81:
        raise ValueError(f"Expected puzzles of shape [B, 81], got {tuple(puzzles.shape)}.")
    if solutions.shape != puzzles.shape:
        raise ValueError(
            f"solutions shape {tuple(solutions.shape)} must match puzzles {tuple(puzzles.shape)}."
        )
    if not (0.0 < t_min <= 1.0):
        raise ValueError(f"t_min must be in (0, 1], got {t_min}.")

    batch_size = puzzles.shape[0]
    device = puzzles.device
    puzzles_long = puzzles.to(dtype=torch.long)
    solutions_long = solutions.to(device=device, dtype=torch.long)

    clue_mask = puzzles_long > 0
    blank_mask = ~clue_mask

    u_t = _rand((batch_size,), device=device, generator=generator)
    t = t_min + (1.0 - t_min) * u_t

    u_cell = _rand((batch_size, 81), device=device, generator=generator)
    mask_bool = blank_mask & (u_cell < t.unsqueeze(1))

    # Guarantee at least 1 masked blank cell per sample that contains any blanks.
    if batch_size > 0:
        needs_mask = blank_mask.any(dim=1) & (~mask_bool.any(dim=1))
        pick = u_cell.masked_fill(clue_mask, 2.0).argmin(dim=1)
        forced = F.one_hot(pick, num_classes=81).to(dtype=torch.bool) & needs_mask.unsqueeze(1)
        mask_bool = mask_bool | forced

    base = torch.where(clue_mask, puzzles_long, solutions_long)
    x_t = torch.where(mask_bool, torch.zeros_like(base), base)
    return x_t, mask_bool, t


def masked_diffusion_loss(
    model: SudokuDiT,
    puzzles: torch.Tensor,
    solutions: torch.Tensor,
    rule_masks: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute time-weighted masked cross-entropy loss strictly over masked cells."""
    x_t, mask_bool, t = corrupt_masked_batch(puzzles, solutions, generator=generator)
    logits = model(x_t, t, rule_masks).float()
    if logits.shape != (puzzles.shape[0], 81, 9):
        raise ValueError(
            f"Expected model logits shape {(puzzles.shape[0], 81, 9)}, got {tuple(logits.shape)}."
        )

    targets = solutions.to(dtype=torch.long) - 1
    safe_targets = torch.where(mask_bool, targets, torch.full_like(targets, -100))

    ce = F.cross_entropy(
        logits.reshape(-1, 9),
        safe_targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(targets)

    weights = (1.0 / t.clamp(min=0.1)).unsqueeze(1) * mask_bool.to(dtype=torch.float32)
    total_weight = weights.sum().clamp(min=1e-8)
    loss = (ce * weights).sum() / total_weight

    with torch.no_grad():
        masked_count = int(mask_bool.sum().item())
        if masked_count > 0:
            preds = logits.argmax(dim=-1)
            correct = int(((preds == targets) & mask_bool).sum().item())
            masked_acc = correct / masked_count
        else:
            masked_acc = 1.0

    return loss, {"loss": float(loss.detach().item()), "masked_acc": float(masked_acc)}


def sample_masked(
    model: SudokuDiT,
    puzzles: torch.Tensor,
    rule_masks: torch.Tensor,
    *,
    steps: int = 32,
    strategy: str = "margin",
    temperature: float = 0.0,
    constraint_guidance: bool = False,
    generator: torch.Generator | None = None,
    record_trajectory: bool = False,
) -> tuple[torch.Tensor, list[dict[str, Any]] | None]:
    """Iterative cosine-schedule masked diffusion sampler with optional peer constraint guidance."""
    if puzzles.ndim != 2 or puzzles.shape[1] != 81:
        raise ValueError(f"Expected puzzles of shape [B, 81], got {tuple(puzzles.shape)}.")
    if rule_masks.ndim != 2 or rule_masks.shape[0] != puzzles.shape[0]:
        raise ValueError(
            f"Expected rule_masks shape [B, R] matching batch {puzzles.shape[0]}, "
            f"got {tuple(rule_masks.shape)}."
        )
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {_VALID_STRATEGIES}.")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}.")

    batch_size = puzzles.shape[0]
    device = puzzles.device
    clues = puzzles.to(dtype=torch.long)
    clue_mask = clues > 0
    x = clues.clone()
    initial_blanks = (~clue_mask).sum(dim=1)
    peer_adj = _build_peer_adjacency(rule_masks, device) if constraint_guidance else None
    trajectory: list[dict[str, Any]] | None = [] if record_trajectory else None

    with torch.no_grad():
        for step_idx in range(steps):
            t_cur = math.cos(0.5 * math.pi * (step_idx / steps))
            t_next = (
                0.0 if step_idx == steps - 1 else math.cos(0.5 * math.pi * ((step_idx + 1) / steps))
            )
            t_tensor = torch.full((batch_size,), t_cur, device=device, dtype=torch.float32)

            logits = model(x, t_tensor, rule_masks).float()
            if peer_adj is not None and batch_size > 0:
                fixed_oh = F.one_hot(x.clamp(0, 9), num_classes=10)[..., 1:].to(dtype=torch.float32)
                forbidden = torch.bmm(peer_adj, fixed_oh) > 0.5
                all_forbidden = forbidden.all(dim=-1, keepdim=True)
                logits = logits.masked_fill(forbidden & (~all_forbidden), float("-inf"))

            probs = F.softmax(logits, dim=-1)
            max_prob = probs.max(dim=-1).values
            cell_entropy = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)

            if temperature > 0.0 and batch_size > 0:
                scaled_logits = (logits - logits.amax(dim=-1, keepdim=True)) / temperature
                sample_probs = F.softmax(scaled_logits, dim=-1)
                if generator is None:
                    sampled = torch.multinomial(sample_probs.reshape(-1, 9), num_samples=1)
                else:
                    sampled = torch.multinomial(
                        sample_probs.reshape(-1, 9).to(device=generator.device),
                        num_samples=1,
                        generator=generator,
                    ).to(device=device)
                pred_digits = sampled.reshape(batch_size, 81) + 1
            else:
                pred_digits = probs.argmax(dim=-1) + 1

            masked = (x == 0) & (~clue_mask)
            if strategy == "margin":
                top2 = probs.topk(2, dim=-1).values
                scores = top2[..., 0] - top2[..., 1]
            elif strategy == "confidence":
                scores = max_prob
            elif strategy == "entropy":
                scores = -cell_entropy
            else:
                scores = _rand((batch_size, 81), device=device, generator=generator)
            scores = scores.masked_fill(~masked, float("-inf"))

            for b in range(batch_size):
                n_masked = int(masked[b].sum().item())
                if n_masked == 0:
                    continue
                if step_idx == steps - 1:
                    k = n_masked
                else:
                    n_init = int(initial_blanks[b].item())
                    target_remain = int(math.floor(t_next * n_init))
                    k = min(n_masked, max(0, n_masked - target_remain))
                if k > 0:
                    chosen = torch.topk(scores[b], k=k).indices
                    x[b, chosen] = pred_digits[b, chosen]

            x = torch.where(clue_mask, clues, x)

            if trajectory is not None:
                trajectory.append(
                    {
                        "step": step_idx + 1,
                        "t": float(t_cur),
                        "grids": x.detach().cpu().tolist(),
                        "confidence": float(max_prob.mean().item()) if batch_size > 0 else 1.0,
                        "entropy": float(cell_entropy.mean().item()) if batch_size > 0 else 0.0,
                    }
                )

    return x, trajectory
