"""Configuration and presets for the shared SudokuDiT backbone."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

ModelType = Literal["masked", "continuous"]

MODEL_TYPE_TO_ID: dict[str, int] = {
    "masked": 0,
    "continuous": 1,
}

ID_TO_MODEL_TYPE: dict[int, ModelType] = {
    0: "masked",
    1: "continuous",
}

_SIZE_PRESETS: dict[str, dict[str, int]] = {
    "tiny": {
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "d_ff": 128,
    },
    "base": {
        "d_model": 192,
        "n_heads": 6,
        "n_layers": 8,
        "d_ff": 768,
    },
}


@dataclass(frozen=True)
class DiTConfig:
    """Architecture hyperparameters shared across masked and continuous SudokuDiT."""

    model_type: ModelType = "masked"
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 8
    d_ff: int = 768
    num_rules: int = 5
    num_edge_channels: int = 9
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.model_type not in MODEL_TYPE_TO_ID:
            raise ValueError(
                f"Unknown model_type {self.model_type!r}; "
                f"expected one of {tuple(MODEL_TYPE_TO_ID)}."
            )
        if self.d_model <= 0 or self.d_model % 2 != 0:
            raise ValueError(f"d_model must be a positive even integer, got {self.d_model}.")
        if self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by positive n_heads ({self.n_heads})."
            )
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}.")
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}.")
        if self.num_rules <= 0:
            raise ValueError(f"num_rules must be positive, got {self.num_rules}.")
        if self.num_edge_channels <= 0:
            raise ValueError(
                f"num_edge_channels must be positive, got {self.num_edge_channels}."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def model_type_id(self) -> int:
        return MODEL_TYPE_TO_ID[self.model_type]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiTConfig:
        return cls(
            model_type=data["model_type"],
            d_model=int(data["d_model"]),
            n_heads=int(data["n_heads"]),
            n_layers=int(data["n_layers"]),
            d_ff=int(data["d_ff"]),
            num_rules=int(data.get("num_rules", 5)),
            num_edge_channels=int(data.get("num_edge_channels", 9)),
            dropout=float(data.get("dropout", 0.0)),
        )


def make_config(model_type: str, size: str = "base") -> DiTConfig:
    """Create a validated DiTConfig for the given model type ('masked'|'continuous') and size."""
    if model_type not in MODEL_TYPE_TO_ID:
        raise ValueError(
            f"Unknown model_type {model_type!r}; expected one of {tuple(MODEL_TYPE_TO_ID)}."
        )
    if size not in _SIZE_PRESETS:
        raise ValueError(
            f"Unknown size preset {size!r}; expected one of {tuple(_SIZE_PRESETS)}."
        )
    preset = _SIZE_PRESETS[size]
    typed_model: ModelType = "masked" if model_type == "masked" else "continuous"
    return DiTConfig(model_type=typed_model, **preset)
