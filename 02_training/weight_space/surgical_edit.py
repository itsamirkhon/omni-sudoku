"""Surgical Weight-Space Programming (WSP) for trained Masked SudokuDiT.

Performs zero-gradient, zero-dataset weight surgery guided strictly by mechanistic
weight inspection and a 10-puzzle synthetic dev probe (seed=999):
  1. Calibrates under-weighted variant edge biases (anti_king, anti_knight, diagonal,
     hyper) using existing peer-head channel scales (pure weight edit).
  2. Repurposes a harmful/redundant Layer 7 head (L7 H1, identified via head ablation)
     into an explicit Rank-9 Peer-Suppression OV circuit using:
       - uniform peer attention via edge_bias_weight (w_self=-10, w_peers=+14)
       - pure weight-space digit readout V = pinv(tok_emb[0..9])[1:10]
       - exact logit-space inhibitor proj = -alpha * pinv(G), where G maps attn_out
         through Layer 7 gate_msa -> final_norm -> final_adaLN -> head.weight.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from export_sdif.exporter import export_model_to_sdif, load_model_from_sdif

from weight_space.inspect_weights import evaluate_model_on_probes, make_synthetic_dev_probe

EXPORTS_DIR = Path(__file__).resolve().parents[2] / "02_training" / "artifacts" / "exports"
BASE_SDIF = EXPORTS_DIR / "masked_dit.sdif"
OUT_SDIF = EXPORTS_DIR / "masked_dit_surgical.sdif"


def compute_pure_weight_space_matrices(
    model: torch.nn.Module, ref_t: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute digit detector V=[9,d] and logit inverse P_unit=[d,9] from weights."""
    E = model.tok_emb.weight.detach().float()  # [10, d]
    W_pinv = torch.linalg.pinv(E.T)            # [10, d], W_pinv @ E.T == I_10
    v_digits = W_pinv[1:10]                    # [9, d], ~0 on [MASK], ~e_d on digit d

    with torch.no_grad():
        t_tensor = torch.tensor([ref_t], dtype=torch.float32)
        r_tensor = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        cond = model.time_mlp(model.time_embed(t_tensor)) + model.rule_mlp(r_tensor)
        cond_silu = F.silu(cond)
        gate_msa = model.blocks[7].adaLN(cond_silu).chunk(6, dim=-1)[2].squeeze(0)  # [d]
        _, scale_final = model.final_adaLN(cond_silu).chunk(2, dim=-1)
        scale_final = scale_final.squeeze(0)                                         # [d]

        # Effective linear map from Layer 7 attn_out (at fixed norm radius) -> final logits [9]
        # Note: final_norm divides by RMS (~1.0 since norm weights preserve ~unit RMS), so
        # scale_eff = head.weight * ((1 + scale_final) * final_norm.weight * gate_msa)
        eff_vec = (1.0 + scale_final) * model.final_norm.weight.detach().float() * gate_msa
        G = model.head.weight.detach().float() * eff_vec.unsqueeze(0)  # [9, d]
        P_unit = torch.linalg.pinv(G)                                  # [d, 9], G @ P_unit == I_9

    return v_digits, P_unit


def apply_surgical_patch(
    base_model: torch.nn.Module,
    *,
    alpha: float,
    repurpose_head: int = 1,
    ablate_head: int | None = 3,
    calibrate_variant_edges: bool = True,
    v_digits: torch.Tensor,
    P_unit: torch.Tensor,
) -> torch.nn.Module:
    m = copy.deepcopy(base_model)
    d = m.config.d_model
    nh = m.config.n_heads
    hd = d // nh

    with torch.no_grad():
        if calibrate_variant_edges:
            # Boost under-weighted variant channels in peer-attending heads (L4, L5, L7)
            # without touching classic channels (self, row, col, box).
            for li in (4, 5, 7):
                eb = m.blocks[li].edge_bias_weight
                for h in range(nh):
                    if li == 7 and h in (repurpose_head, ablate_head):
                        continue
                    row_col_scale = max(float(eb[h, 1].item()), float(eb[h, 2].item()))
                    if row_col_scale <= 0.5:
                        continue
                    # Bring anti_king (ch 7) and hyper (ch 6) closer to peer scale if suppressed
                    if eb[h, 7].item() < 0.75 * row_col_scale:
                        eb[h, 7] = 0.75 * row_col_scale
                    if eb[h, 8].item() < 0.85 * row_col_scale:
                        eb[h, 8] = 0.85 * row_col_scale
                    if eb[h, 6].item() < 0.75 * row_col_scale:
                        eb[h, 6] = 0.75 * row_col_scale

        if ablate_head is not None and alpha == 0.0:
            s = ablate_head * hd
            e = s + hd
            m.blocks[7].proj.weight[:, s:e].zero_()

        if alpha > 0.0:
            # Install Rank-9 Peer-Suppression OV circuit in Layer 7 `repurpose_head`
            blk7 = m.blocks[7]
            s = repurpose_head * hd
            e = s + hd

            # Q, K = 0 so attention pattern depends strictly on graph edges
            blk7.qkv.weight[0 * d + s : 0 * d + e, :].zero_()
            blk7.qkv.bias[0 * d + s : 0 * d + e].zero_()
            blk7.qkv.weight[1 * d + s : 1 * d + e, :].zero_()
            blk7.qkv.bias[1 * d + s : 1 * d + e].zero_()

            # Uniform peer attention across all active rules (self=-10, active peers=+14)
            blk7.edge_bias_weight[repurpose_head, 0] = -10.0
            blk7.edge_bias_weight[repurpose_head, 1:] = 14.0

            # V = pure weight-space digit detector (first 9 dims of head_dim=32; dims 9..31 = 0)
            blk7.qkv.weight[2 * d + s : 2 * d + e, :].zero_()
            blk7.qkv.bias[2 * d + s : 2 * d + e].zero_()
            blk7.qkv.weight[2 * d + s : 2 * d + s + 9, :] = v_digits

            # proj = -alpha * P_unit (zeroing remaining head_dim cols 9..31)
            blk7.proj.weight[:, s:e].zero_()
            blk7.proj.weight[:, s : s + 9] = -alpha * P_unit

    return m


def count_edited_params(orig: torch.nn.Module, edited: torch.nn.Module) -> tuple[int, int]:
    total = 0
    changed = 0
    for (_, p0), (_, p1) in zip(orig.named_parameters(), edited.named_parameters(), strict=True):
        total += p0.numel()
        changed += int((p0.detach() != p1.detach()).sum().item())
    return changed, total


def main() -> None:
    probes = make_synthetic_dev_probe(seed=999)
    base = load_model_from_sdif(BASE_SDIF)
    base.eval()
    v_digits, P_unit = compute_pure_weight_space_matrices(base, ref_t=0.5)

    base_res = evaluate_model_on_probes(base, probes)
    print(
        f"Baseline synthetic dev (seed=999): solved={base_res['solved']}/{base_res['total']} "
        f"| cell_acc={base_res['cell_acc']*100:.2f}% "
        f"| avg_conflicts={base_res['avg_conflicts']:.2f}"
    )

    best_score: tuple[int, float, float] | None = None
    best_cfg: dict[str, Any] = {}
    best_model: torch.nn.Module | None = None

    configs = [
        (0.0, 3, False),       # Pure H3 ablation (0.111%)
        (2.0, None, False),    # Pure Rank-9 Peer-Suppression OV in H3 slot (0.445%)
        (5.0, None, False),
        (8.0, None, False),
    ]

    for alpha, abl, edge_cal in configs:
        cand = apply_surgical_patch(
            base,
            alpha=alpha,
            repurpose_head=3,
            ablate_head=abl,
            calibrate_variant_edges=edge_cal,
            v_digits=v_digits,
            P_unit=P_unit,
        )

        res = evaluate_model_on_probes(cand, probes)
        changed, total = count_edited_params(base, cand)
        pct = 100.0 * changed / total
        print(
            f"  alpha={alpha:4.1f}, abl={str(abl):4s}, edge={str(edge_cal):5s}: "
            f"solved={res['solved']:2d}/{res['total']} | cell_acc={res['cell_acc']*100:6.2f}% | "
            f"conflicts={res['avg_conflicts']:.2f} | edited={changed:,} ({pct:.3f}%)"
        )
        rank = (res["solved"], res["cell_acc"], -res["avg_conflicts"])
        if best_score is None or rank > best_score:
            best_score = rank
            best_cfg = {
                "alpha": alpha,
                "repurpose_head": 3,
                "ablate_head": abl,
                "edge_cal": edge_cal,
                "changed": changed,
                "total": total,
            }
            best_model = cand

    assert best_model is not None
    export_model_to_sdif(best_model, OUT_SDIF)
    print(f"\nExported best surgical model -> {OUT_SDIF}")
    print(f"Best config (selected strictly on seed=999 dev probe): {best_cfg} "
          f"({100.0 * best_cfg['changed'] / best_cfg['total']:.3f}% weights modified)")


if __name__ == "__main__":
    main()
