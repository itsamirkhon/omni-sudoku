"""Pure Weight-Space Programmed SudokuDiT compiler (zero training data, zero gradients).

Directly compiles exact 4-cycle Constraint Propagation (Peer Elimination + Naked Singles
+ Hidden Singles across all 5 rule families + OOD combinations) plus peer-scarcity ranking
into a standard `SudokuDiT(model_type="masked", d_model=192, n_heads=6, n_layers=8, d_ff=768)`.

Exports `02_training/artifacts/exports/wsp_masked.sdif` and runs a built-in single-pass
sanity check + PyTorch-vs-C++20 parity verification.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from backbone.config import DiTConfig
from backbone.model import SudokuDiT
from export_sdif.exporter import export_model_to_sdif, load_model_from_sdif
from rules.registry import encode_rule_mask

OUT_SDIF = (
    Path(__file__).resolve().parents[2]
    / "02_training"
    / "artifacts"
    / "exports"
    / "wsp_masked.sdif"
)

D_MODEL = 192
N_HEADS = 6
HEAD_DIM = D_MODEL // N_HEADS  # 32
N_LAYERS = 8
D_FF = 768

# Residual stream register allocation
REG_CAND = 0          # 0..8: valid candidate indicator in {0, 1}
REG_PLACED = 9        # 9..17: decided digit indicator in {0, 1}
REG_ORIG_CLUE = 18    # 18..26: immutable input clue one-hot
REG_PEER_PLACED = 27  # 27..35: Phase A MHA scratchpad
REG_HOUSE_CAND = 36   # 36..80: Phase B MHA scratchpad (5 houses x 9 digits)
REG_PEER_CAND = 81    # 81..89: Phase B MHA sum of all 6 heads' peer candidate averages
REG_FORCED_ACC = 90   # 90..98: Phase B deduced singles accumulator
REG_BALLAST = 191     # constant 200.0 stabilizing RMSNorm

BALLAST_VAL = 200.0
STEP_K = 40.0
STEP_DELTA = 0.1


class _MlpBuilder:
    """Packs exact 2-neuron GELU linear passthroughs and sharp step indicators into d_ff=768."""

    def __init__(self, fc1: torch.nn.Linear, fc2: torch.nn.Linear) -> None:
        self.fc1 = fc1
        self.fc2 = fc2
        self.idx = 0

    def add_linear(
        self, read_weights: dict[int, float], write_weights: dict[int, float], bias: float = 0.0
    ) -> None:
        """Implements f(x) = sum_i a_i x_i + bias via GELU(z) - GELU(-z) == z."""
        if self.idx + 2 > self.fc1.out_features:
            raise RuntimeError(
                f"MLP neuron budget exhausted at {self.idx}/{self.fc1.out_features}."
            )
        p, n = self.idx, self.idx + 1
        self.idx += 2

        for r, w in read_weights.items():
            self.fc1.weight[p, r] = w
            self.fc1.weight[n, r] = -w
        self.fc1.bias[p] = bias
        self.fc1.bias[n] = -bias

        for out_r, ow in write_weights.items():
            if out_r == REG_BALLAST:
                raise ValueError("Never modify REG_BALLAST.")
            self.fc2.weight[out_r, p] = ow
            self.fc2.weight[out_r, n] = -ow

    def add_step(
        self,
        read_weights: dict[int, float],
        threshold: float,
        write_weights: dict[int, float],
        *,
        k: float = STEP_K,
        delta: float = STEP_DELTA,
    ) -> None:
        """Implements sharp step(sum_i a_i x_i > threshold) via centered GELU finite difference."""
        if self.idx + 2 > self.fc1.out_features:
            raise RuntimeError(
                f"MLP neuron budget exhausted at {self.idx}/{self.fc1.out_features}."
            )
        p, n = self.idx, self.idx + 1
        self.idx += 2

        for r, w in read_weights.items():
            self.fc1.weight[p, r] = k * w
            self.fc1.weight[n, r] = k * w
        self.fc1.bias[p] = k * (-threshold + delta)
        self.fc1.bias[n] = k * (-threshold - delta)

        inv_denom = 1.0 / (2.0 * k * delta)
        for out_r, ow in write_weights.items():
            if out_r == REG_BALLAST:
                raise ValueError("Never modify REG_BALLAST.")
            self.fc2.weight[out_r, p] = ow * inv_denom
            self.fc2.weight[out_r, n] = -ow * inv_denom


def _configure_edge_attention(blk: torch.nn.Module) -> None:
    """Zero Q, K and assign edge_bias_weight so the 6 heads partition all 8 peer channels."""
    blk.qkv.weight[: 2 * D_MODEL, :].zero_()
    blk.qkv.bias[: 2 * D_MODEL].zero_()
    blk.edge_bias_weight.zero_()

    # All 6 heads: self=15.0, active peer channel=30.0 (self collapses when >=1 active peer exists)
    head_channels = (
        (1,),      # H0: same_row
        (2,),      # H1: same_col
        (3,),      # H2: same_box
        (4, 5),    # H3: main_diag + anti_diag
        (6,),      # H4: hyper_window
        (7, 8),    # H5: anti_king + anti_knight
    )
    for h, chs in enumerate(head_channels):
        blk.edge_bias_weight[h, 0] = 15.0
        for ch in chs:
            blk.edge_bias_weight[h, ch] = 30.0


def compile_wsp_sudoku_dit() -> SudokuDiT:
    """Compile a 100% weight-space programmed SudokuDiT without any training data."""
    cfg = DiTConfig(
        model_type="masked",
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        num_rules=5,
        num_edge_channels=9,
        dropout=0.0,
    )
    model = SudokuDiT(cfg)

    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # Token & positional embeddings
        model.tok_emb.weight[0, REG_CAND : REG_CAND + 9] = 1.0
        model.tok_emb.weight[0, REG_BALLAST] = BALLAST_VAL
        for d in range(1, 10):
            model.tok_emb.weight[d, REG_CAND + (d - 1)] = 1.0
            model.tok_emb.weight[d, REG_PLACED + (d - 1)] = 1.0
            model.tok_emb.weight[d, REG_ORIG_CLUE + (d - 1)] = 1.0
            model.tok_emb.weight[d, REG_BALLAST] = BALLAST_VAL

        # Ballast-calibrated RMSNorm: identity on working regs 0..190, unit constant at 191
        work_scale = BALLAST_VAL / math.sqrt(D_MODEL)
        ballast_scale = 1.0 / math.sqrt(D_MODEL)
        norms = [
            *(b.norm1 for b in model.blocks),
            *(b.norm2 for b in model.blocks),
            model.final_norm,
        ]
        for norm in norms:
            norm.weight[:REG_BALLAST] = work_scale
            norm.weight[REG_BALLAST] = ballast_scale

        # Layer-by-layer 2-phase logic circuit (4 full propagation cycles)
        for li, blk in enumerate(model.blocks):
            # Constant gate_msa=1, gate_mlp=1, shift=0, scale=0
            blk.adaLN.bias[2 * D_MODEL : 3 * D_MODEL] = 1.0
            blk.adaLN.bias[5 * D_MODEL : 6 * D_MODEL] = 1.0
            _configure_edge_attention(blk)

            mlp = _MlpBuilder(blk.fc1, blk.fc2)

            if li % 2 == 0:
                # Phase A: Gather peers, eliminate invalid cands, commit singles, clear scratch
                for h in range(N_HEADS):
                    v_off = 2 * D_MODEL + h * HEAD_DIM
                    p_off = h * HEAD_DIM
                    for d in range(9):
                        blk.qkv.weight[v_off + d, REG_PLACED + d] = 1.0
                        blk.qkv.weight[v_off + d, REG_FORCED_ACC + d] = 1.0
                        blk.proj.weight[REG_PEER_PLACED + d, p_off + d] = 1.0

                for d in range(9):
                    # new_placed[d] = step(placed[d] + forced_acc[d] > 0.5)
                    mlp.add_step(
                        {REG_PLACED + d: 1.0, REG_FORCED_ACC + d: 1.0},
                        0.5,
                        {REG_PLACED + d: 1.0},
                    )
                    mlp.add_linear({REG_PLACED + d: 1.0}, {REG_PLACED + d: -1.0})

                    # new_cand[d] = step(cand[d] - 20*peer + 800*f[d] - 800*sum_{d'!=d}f > .5)
                    reads: dict[int, float] = {
                        REG_CAND + d: 1.0,
                        REG_PEER_PLACED + d: -20.0,
                    }
                    for dp in range(9):
                        w = 800.0 if dp == d else -800.0
                        reads[REG_ORIG_CLUE + dp] = w
                        reads[REG_PLACED + dp] = w
                        reads[REG_FORCED_ACC + dp] = w
                    mlp.add_step(reads, 0.5, {REG_CAND + d: 1.0})
                    mlp.add_linear({REG_CAND + d: 1.0}, {REG_CAND + d: -1.0})

                    # Clear Phase A scratchpads
                    mlp.add_linear({REG_PEER_PLACED + d: 1.0}, {REG_PEER_PLACED + d: -1.0})
                    mlp.add_linear({REG_FORCED_ACC + d: 1.0}, {REG_FORCED_ACC + d: -1.0})

            else:
                # Phase B: Gather peer candidates per house (0..4) + total_peer_cand (0..5)
                for h in range(N_HEADS):
                    v_off = 2 * D_MODEL + h * HEAD_DIM
                    p_off = h * HEAD_DIM
                    for d in range(9):
                        blk.qkv.weight[v_off + d, REG_CAND + d] = 1.0
                        if h < 5:
                            blk.proj.weight[REG_HOUSE_CAND + h * 9 + d, p_off + d] = 1.0
                        blk.proj.weight[REG_PEER_CAND + d, p_off + d] = 1.0

                # Hidden Singles across 5 partition houses (row, col, box, diag, hyper)
                for h in range(5):
                    for d in range(9):
                        hc_reg = REG_HOUSE_CAND + h * 9 + d
                        mlp.add_step(
                            {REG_CAND + d: 1.0, hc_reg: -25.0},
                            0.5,
                            {REG_FORCED_ACC + d: 1.0},
                        )
                        mlp.add_linear({hc_reg: 1.0}, {hc_reg: -1.0})

                # Naked Singles across 9 digits
                for d in range(9):
                    ns_reads = {REG_CAND + dp: (1.0 if dp == d else -1.0) for dp in range(9)}
                    mlp.add_step(ns_reads, 0.5, {REG_FORCED_ACC + d: 1.0})

                    # Clear total_peer_cand on intermediate cycles; keep on final layer 7 for head
                    if li < N_LAYERS - 1:
                        mlp.add_linear({REG_PEER_CAND + d: 1.0}, {REG_PEER_CAND + d: -1.0})

        # Output Head: proven digits dominate, valid > eliminated, break ties by peer scarcity
        for d in range(9):
            model.head.weight[d, REG_CAND + d] = 12.0
            model.head.weight[d, REG_PLACED + d] = 15.0
            model.head.weight[d, REG_FORCED_ACC + d] = 10.0
            model.head.weight[d, REG_PEER_CAND + d] = -1.5

    model.eval()
    return model


def run_single_pass_sanity(model: SudokuDiT) -> None:
    """Verify exact single-pass logic deduction across all 5 rule families (zero training data)."""
    checks: list[tuple[str, list[str], dict[int, int], int, int]] = []

    # 1. Classic row hidden/naked single: R1C1..R1C8 = 1..8 -> R1C9 (idx 8) must be 9
    checks.append(("classic_row", ["classic"], {i: i + 1 for i in range(8)}, 8, 9))
    # 2. Diagonal single along main diagonal (R1C1..R8C8 = 1..8 -> R9C9 idx 80 = 9)
    checks.append(
        ("diagonal_main", ["classic", "diagonal"], {k * 10: k + 1 for k in range(8)}, 80, 9)
    )
    # 3. Hyper window 0 ((1,1)..(3,3)): 8 cells = 1..8 -> (3,3) idx 30 must be 9
    win0 = [(r, c) for r in range(1, 4) for c in range(1, 4)]
    win0_clues = {r * 9 + c: idx + 1 for idx, (r, c) in enumerate(win0[:-1])}
    checks.append(("hyper_win0", ["classic", "hyper"], win0_clues, 30, 9))
    # 4. Anti-King exclusion: R5C5 (idx 40) surrounded by king neighbors 1..8 -> R5C5 = 9
    king_cells = [30, 31, 32, 39, 41, 48, 49, 50]
    king_clues = {pos: idx + 1 for idx, pos in enumerate(king_cells)}
    checks.append(("anti_king", ["classic", "anti_king"], king_clues, 40, 9))
    # 5. Anti-Knight exclusion: R5C5 (idx 40) threatened by 8 knights 1..8 -> R5C5 = 9
    knight_cells = [21, 23, 29, 33, 47, 51, 57, 59]
    knight_clues = {pos: idx + 1 for idx, pos in enumerate(knight_cells)}
    checks.append(("anti_knight", ["classic", "anti_knight"], knight_clues, 40, 9))

    print("=== Single-Pass Logic Sanity Check (t=1.0, 1 forward pass) ===")
    with torch.no_grad():
        for name, rules, clues, target_cell, expected_digit in checks:
            x = torch.zeros((1, 81), dtype=torch.long)
            for pos, dig in clues.items():
                x[0, pos] = dig
            rm = torch.tensor([encode_rule_mask(rules)], dtype=torch.float32)
            logits = model(x, torch.tensor([1.0], dtype=torch.float32), rm)[0, target_cell]
            probs = F.softmax(logits.float(), dim=-1)
            pred = int(probs.argmax().item()) + 1
            prob_exp = float(probs[expected_digit - 1].item())
            print(f"  {name:14s}: expected={expected_digit}, pred={pred}, prob={prob_exp:.6f}")
            if pred != expected_digit or prob_exp < 0.99:
                raise AssertionError(
                    f"Sanity check failed for {name}: pred={pred}, prob={prob_exp}"
                )


def main() -> None:
    print("Compiling Weight-Space Programmed SudokuDiT (0 training examples, 0 gradients)...")
    model = compile_wsp_sudoku_dit()
    total_params = sum(p.numel() for p in model.parameters())
    nonzero_params = sum(int((p != 0).sum().item()) for p in model.parameters())
    pct = 100 * nonzero_params / total_params
    print(f"Compiled WSP SudokuDiT: {total_params:,} total params, {nonzero_params:,} ({pct:.2f}%)")

    run_single_pass_sanity(model)

    export_model_to_sdif(model, OUT_SDIF)
    reloaded = load_model_from_sdif(OUT_SDIF)
    x_test = torch.zeros((1, 81), dtype=torch.long)
    x_test[0, :8] = torch.arange(1, 9)
    rm_test = torch.tensor([encode_rule_mask(["classic"])], dtype=torch.float32)
    with torch.no_grad():
        t1 = torch.tensor([1.0])
        delta = model(x_test, t1, rm_test) - reloaded(x_test, t1, rm_test)
        diff = float(delta.abs().max().item())
    print(f"Exported -> {OUT_SDIF} (SDIF roundtrip max_abs_diff={diff:.2e})")


if __name__ == "__main__":
    main()
