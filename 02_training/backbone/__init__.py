"""Shared Graph-Biased Diffusion Transformer (SudokuDiT) backbone."""

from backbone.config import ID_TO_MODEL_TYPE, MODEL_TYPE_TO_ID, DiTConfig, make_config
from backbone.edge_graph import BASE_EDGE_MASKS, CHANNEL_TO_RULE_BIT, build_batch_edge_tensor
from backbone.model import DiTBlock, RMSNorm, SinusoidalTimeEmbedding, SudokuDiT

__all__ = [
    "BASE_EDGE_MASKS",
    "CHANNEL_TO_RULE_BIT",
    "DiTBlock",
    "DiTConfig",
    "ID_TO_MODEL_TYPE",
    "MODEL_TYPE_TO_ID",
    "RMSNorm",
    "SinusoidalTimeEmbedding",
    "SudokuDiT",
    "build_batch_edge_tensor",
    "make_config",
]
