"""C++20-friendly Graph-Biased Diffusion Transformer (SudokuDiT) backbone."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from rules.registry import EDGE_CHANNEL_NAMES, RULE_ORDER

from backbone.config import DiTConfig
from backbone.edge_graph import build_batch_edge_tensor

NUM_CELLS = 81
NUM_DIGITS = 9
CONTINUOUS_INPUT_DIM = 19  # [x_t (9), self_cond_x0 (9), clue_mask (1)]


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in fp32 for AMP/C++20 stability)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"RMSNorm dim must be positive, got {dim}.")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(dtype=x.dtype) * self.weight


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous diffusion time t in [0, 1]."""

    def __init__(
        self,
        dim: int,
        max_period: float = 10000.0,
        time_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"SinusoidalTimeEmbedding dim must be positive even, got {dim}.")
        self.dim = dim
        self.max_period = max_period
        self.time_scale = time_scale

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 1:
            raise ValueError(f"Expected 1D timestep tensor [B], got shape {tuple(t.shape)}.")
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )
        args = (t.float() * self.time_scale).unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class DiTBlock(nn.Module):
    """AdaLN-Zero Transformer block with learned per-head 9-channel Sudoku edge bias."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        num_edge_channels: int = 9,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.edge_bias_weight = nn.Parameter(torch.zeros(n_heads, num_edge_channels))

        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.fc2 = nn.Linear(d_ff, d_model, bias=True)

        # AdaLN-Zero: 6 modulation vectors (shift/scale/gate for MSA and FFN), zero-initialized.
        self.adaLN = nn.Linear(d_model, 6 * d_model, bias=True)
        nn.init.zeros_(self.adaLN.weight)
        nn.init.zeros_(self.adaLN.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        edge_tensor: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(
            F.silu(cond)
        ).chunk(6, dim=-1)

        # Edge-biased multi-head self-attention
        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        edge_bias = torch.einsum(
            "hk,bkij->bhij",
            self.edge_bias_weight.to(dtype=attn_logits.dtype),
            edge_tensor.to(dtype=attn_logits.dtype),
        )
        attn_weights = F.softmax(attn_logits + edge_bias, dim=-1)
        if self.dropout > 0.0 and self.training:
            attn_weights = F.dropout(attn_weights, p=self.dropout, training=True)

        attn_out = torch.matmul(attn_weights, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        attn_out = self.proj(attn_out)
        if self.dropout > 0.0 and self.training:
            attn_out = F.dropout(attn_out, p=self.dropout, training=True)
        x = x + gate_msa.unsqueeze(1) * attn_out

        # Feed-forward network with C++20-friendly tanh-approximate GELU
        h = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        ffn_out = self.fc2(F.gelu(self.fc1(h), approximate="tanh"))
        if self.dropout > 0.0 and self.training:
            ffn_out = F.dropout(ffn_out, p=self.dropout, training=True)
        x = x + gate_mlp.unsqueeze(1) * ffn_out
        return x


class SudokuDiT(nn.Module):
    """Rule-conditioned Graph-Biased Diffusion Transformer for 9x9 Sudoku."""

    def __init__(self, config: DiTConfig) -> None:
        super().__init__()
        if config.num_rules != len(RULE_ORDER):
            raise ValueError(
                f"SudokuDiT requires num_rules={len(RULE_ORDER)}, got {config.num_rules}."
            )
        if config.num_edge_channels != len(EDGE_CHANNEL_NAMES):
            raise ValueError(
                f"SudokuDiT requires num_edge_channels={len(EDGE_CHANNEL_NAMES)}, "
                f"got {config.num_edge_channels}."
            )
        self.config = config

        if config.model_type == "masked":
            # 0 = [MASK], 1..9 = digits
            self.tok_emb = nn.Embedding(NUM_DIGITS + 1, config.d_model)
            self.in_proj = None
        else:
            self.tok_emb = None
            self.in_proj = nn.Linear(CONTINUOUS_INPUT_DIM, config.d_model, bias=True)

        self.pos_emb = nn.Parameter(torch.empty(1, NUM_CELLS, config.d_model))
        nn.init.normal_(self.pos_emb, std=0.02)

        self.time_embed = SinusoidalTimeEmbedding(config.d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_model, bias=True),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model, bias=True),
        )
        self.rule_mlp = nn.Sequential(
            nn.Linear(config.num_rules, config.d_model, bias=True),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model, bias=True),
        )

        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    num_edge_channels=config.num_edge_channels,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.final_norm = RMSNorm(config.d_model)
        self.final_adaLN = nn.Linear(config.d_model, 2 * config.d_model, bias=True)
        nn.init.zeros_(self.final_adaLN.weight)
        nn.init.zeros_(self.final_adaLN.bias)

        self.head = nn.Linear(config.d_model, NUM_DIGITS, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        rule_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Predict per-cell 9-digit logits / denoised one-hot scores `[B, 81, 9]`.

        Args:
            x: For `masked`, integer tensor `[B, 81]` with values in `0..9`.
               For `continuous`, float tensor `[B, 81, 19]`.
            t: Float tensor `[B]` of diffusion timesteps in `[0, 1]`.
            rule_masks: Binary tensor `[B, 5]` aligned with `RULE_ORDER`.
        """
        if self.config.model_type == "masked":
            if x.ndim != 2 or x.shape[1] != NUM_CELLS:
                raise ValueError(
                    f"Masked SudokuDiT expects x of shape [B, {NUM_CELLS}], got {tuple(x.shape)}."
                )
            if x.is_floating_point():
                raise ValueError(
                    f"Masked SudokuDiT expects integer token tensor x, got dtype {x.dtype}."
                )
            assert self.tok_emb is not None
            h = self.tok_emb(x.long())
        else:
            if x.ndim != 3 or x.shape[1:] != (NUM_CELLS, CONTINUOUS_INPUT_DIM):
                raise ValueError(
                    f"Continuous SudokuDiT expects x of shape [B, {NUM_CELLS}, "
                    f"{CONTINUOUS_INPUT_DIM}], got {tuple(x.shape)}."
                )
            if not x.is_floating_point():
                raise ValueError(
                    f"Continuous SudokuDiT expects floating-point tensor x, got dtype {x.dtype}."
                )
            assert self.in_proj is not None
            h = self.in_proj(x)

        bsz = h.shape[0]
        if t.ndim != 1 or t.shape[0] != bsz:
            raise ValueError(
                f"Expected t of shape [{bsz}], got {tuple(t.shape)}."
            )
        if rule_masks.ndim != 2 or rule_masks.shape != (bsz, self.config.num_rules):
            raise ValueError(
                f"Expected rule_masks of shape [{bsz}, {self.config.num_rules}], "
                f"got {tuple(rule_masks.shape)}."
            )

        h = h + self.pos_emb.to(dtype=h.dtype)

        t_emb = self.time_embed(t).to(dtype=h.dtype)
        rule_vec = rule_masks.to(dtype=h.dtype)
        cond = self.time_mlp(t_emb) + self.rule_mlp(rule_vec)

        edge_tensor = build_batch_edge_tensor(rule_masks)
        for block in self.blocks:
            h = block(h, cond, edge_tensor)

        shift_final, scale_final = self.final_adaLN(F.silu(cond)).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift_final, scale_final)
        return self.head(h)
