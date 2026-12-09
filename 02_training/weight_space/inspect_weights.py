"""Mechanistic diagnosis of trained Masked-DiT on synthetic dev probes (seed=999).

Strictly zero dataset.sqlite / samples.json access: every probe puzzle is generated
freshly on the fly via solver_generator.generate_puzzle(seed=999).
"""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from export_sdif.exporter import load_model_from_sdif
from masked_diffusion.diffusion import sample_masked
from rules.registry import encode_rule_mask
from rules.validator import find_rule_conflicts, is_valid_solution
from solver_generator.generator import generate_puzzle

MASKED_SDIF = (
    Path(__file__).resolve().parents[2]
    / "02_training"
    / "artifacts"
    / "exports"
    / "masked_dit.sdif"
)

DEV_SPEC: tuple[tuple[str, str], ...] = (
    ("classic", "hard"),
    ("classic", "medium"),
    ("classic", "hard"),
    ("classic", "medium"),
    ("classic+diagonal", "hard"),
    ("classic+diagonal", "medium"),
    ("classic+diagonal", "hard"),
    ("classic+diagonal", "medium"),
    ("classic+anti_king", "hard"),
    ("classic+anti_king", "medium"),
    ("classic+anti_king", "hard"),
    ("classic+anti_king", "medium"),
    ("classic+anti_knight", "hard"),
    ("classic+anti_knight", "medium"),
    ("classic+anti_knight", "hard"),
    ("classic+anti_knight", "medium"),
    ("classic+hyper", "hard"),
    ("classic+hyper", "medium"),
    ("classic+hyper", "hard"),
    ("classic+hyper", "medium"),
)


def make_synthetic_dev_probe(seed: int = 999) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    probes: list[dict[str, Any]] = []
    for rk, diff in DEV_SPEC:
        g = generate_puzzle(rk, rng=rng, target_difficulty=diff, max_attempts=12)
        probes.append(
            {
                "puzzle": g.puzzle,
                "solution": g.solution,
                "rules": list(g.rule_ids),
                "rule_key": g.rule_key,
                "difficulty": g.difficulty,
                "rule_mask": encode_rule_mask(g.rule_ids),
            }
        )
    return probes


def evaluate_model_on_probes(
    model: torch.nn.Module, probes: list[dict[str, Any]]
) -> dict[str, Any]:
    puzzles_t = torch.tensor(
        [[int(c) for c in p["puzzle"]] for p in probes], dtype=torch.long
    )
    rm_t = torch.tensor([p["rule_mask"] for p in probes], dtype=torch.float32)
    gen = torch.Generator().manual_seed(42)
    preds_t, _ = sample_masked(
        model, puzzles_t, rm_t, steps=32, strategy="margin", temperature=0.0, generator=gen
    )
    preds = preds_t.tolist()
    solved = 0
    correct_cells = 0
    total_conflicts = 0
    for p, pred_row in zip(probes, preds, strict=True):
        pred_str = "".join(str(v) for v in pred_row)
        confs = find_rule_conflicts(pred_row, p["rules"])
        total_conflicts += len(confs)
        if is_valid_solution(pred_row, p["rules"], [int(c) for c in p["puzzle"]]):
            solved += 1
        correct_cells += sum(a == b for a, b in zip(pred_str, p["solution"], strict=True))
    return {
        "solved": solved,
        "total": len(probes),
        "cell_acc": correct_cells / (len(probes) * 81.0),
        "avg_conflicts": total_conflicts / len(probes),
    }


def collect_layer7_norm1_activations(
    model: torch.nn.Module, probes: list[dict[str, Any]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture norm1(h_7_in) across steps/cells together with current tokens and clue masks."""
    captured: list[torch.Tensor] = []

    def hook_fn(_mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        captured.append(out.detach().cpu())

    handle = model.blocks[7].norm1.register_forward_hook(hook_fn)
    tokens_log: list[torch.Tensor] = []
    puzzles_t = torch.tensor([[int(c) for c in p["puzzle"]] for p in probes], dtype=torch.long)
    rm_t = torch.tensor([p["rule_mask"] for p in probes], dtype=torch.float32)

    try:
        # Capture initial step (t=1.0) and half-unmasked state via trajectory
        with torch.no_grad():
            t0 = torch.ones((len(probes),), dtype=torch.float32)
            _ = model(puzzles_t, t0, rm_t)
            tokens_log.append(puzzles_t.clone())

            # Partial state (step 16 of 32)
            gen = torch.Generator().manual_seed(42)
            _, traj = sample_masked(
                model,
                puzzles_t,
                rm_t,
                steps=32,
                strategy="margin",
                temperature=0.0,
                generator=gen,
                record_trajectory=True,
            )
            assert traj is not None
            mid_tokens = torch.tensor(traj[15]["grids"], dtype=torch.long)
            captured_mid_start = len(captured)
            t_mid = torch.full((len(probes),), traj[15]["t"], dtype=torch.float32)
            _ = model(mid_tokens, t_mid, rm_t)
            tokens_log.append(mid_tokens)
    finally:
        handle.remove()

    # Keep only initial (index 0) and manual mid (last captured) forward calls
    h_init = captured[0]
    h_mid = captured[captured_mid_start]
    h_all = torch.cat([h_init, h_mid], dim=0).reshape(-1, model.config.d_model)
    tok_all = torch.cat(tokens_log, dim=0).reshape(-1)
    clue_all = torch.cat([puzzles_t > 0, puzzles_t > 0], dim=0).reshape(-1)
    return h_all, tok_all, clue_all


def main() -> None:
    print("Generating 10 synthetic dev probes (seed=999)...")
    probes = make_synthetic_dev_probe(seed=999)
    for i, p in enumerate(probes):
        clues = sum(1 for c in p["puzzle"] if c != "0")
        print(f"  probe[{i}]: {p['rule_key']:22s} diff={p['difficulty']:6s} clues={clues}")

    model = load_model_from_sdif(MASKED_SDIF)
    model.eval()
    d = model.config.d_model
    nh = model.config.n_heads
    hd = d // nh

    base = evaluate_model_on_probes(model, probes)
    print(f"\nBaseline dev probe: solved={base['solved']}/{base['total']}, "
          f"cell_acc={base['cell_acc']*100:.2f}%, avg_conflicts={base['avg_conflicts']:.2f}")

    print("\n=== Layer 7 Single-Head Ablation (zeroing proj[:, h*32:(h+1)*32]) ===")
    for h in range(nh):
        m_abl = copy.deepcopy(model)
        with torch.no_grad():
            m_abl.blocks[7].proj.weight[:, h * hd : (h + 1) * hd].zero_()
        res = evaluate_model_on_probes(m_abl, probes)
        ds = res["solved"] - base["solved"]
        dc = res["avg_conflicts"] - base["avg_conflicts"]
        da = (res["cell_acc"] - base["cell_acc"]) * 100.0
        print(
            f"  Ablate L7 H{h}: solved={res['solved']}/{res['total']} ({ds:+d}), "
            f"cell_acc={res['cell_acc']*100:.2f}% ({da:+.2f}pp), "
            f"avg_conflicts={res['avg_conflicts']:.2f} ({dc:+.2f})"
        )

    print("\n=== Logit-Lens Alignment at Layer 7 norm1(h_7_in) ===")
    h_all, tok_all, clue_all = collect_layer7_norm1_activations(model, probes)
    head_w = model.head.weight.detach()  # [9, 192]
    tok_emb = model.tok_emb.weight.detach()[1:10]  # [9, 192]

    for split_name, sel in [("Clued cells", clue_all & (tok_all > 0)),
                            ("Unmasked non-clue cells", (~clue_all) & (tok_all > 0))]:
        means = []
        for dig in range(1, 10):
            pts = h_all[sel & (tok_all == dig)]
            means.append(pts.mean(dim=0))
        M = torch.stack(means)  # [9, 192]
        # Cosine similarity with head.weight and tok_emb
        Mn = F.normalize(M, dim=-1)
        Hn = F.normalize(head_w, dim=-1)
        Tn = F.normalize(tok_emb, dim=-1)
        sim_h = Mn @ Hn.T
        sim_t = Mn @ Tn.T
        proj_h = M @ head_w.T
        h_diag = proj_h.diag().mean().item()
        h_off = (proj_h.sum() - proj_h.trace()).item() / 72.0
        # 9-way nearest-mean linear separability on individual points
        pts = h_all[sel]
        labs = tok_all[sel] - 1
        pred_head = (pts @ head_w.T).argmax(dim=-1)
        acc_head = (pred_head == labs).float().mean().item()
        pred_mu = (pts @ Mn.T).argmax(dim=-1)
        acc_mu = (pred_mu == labs).float().mean().item()
        print(f"  {split_name} (n={int(sel.sum().item())}):")
        print(
            f"    dot(mu, head_w): diag={h_diag:+.3f}, off={h_off:+.3f}, "
            f"cos_diag={sim_h.diag().mean():+.3f}"
        )
        print(f"    cos(mu, tok_emb): diag={sim_t.diag().mean():+.3f}")
        print(
            f"    linear probe accuracy: via head.weight={acc_head*100:.1f}%, "
            f"via class-means={acc_mu*100:.1f}%"
        )


if __name__ == "__main__":
    main()
