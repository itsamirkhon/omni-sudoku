"""Binary .sdif (Sudoku Diffusion) v1 format specification for C++20 inference."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from backbone.config import ID_TO_MODEL_TYPE, MODEL_TYPE_TO_ID, DiTConfig

SDIF_MAGIC: bytes = b"SDIF"
SDIF_VERSION: int = 1
HEADER_SIZE: int = 64
ALIGNMENT: int = 64
DTYPE_FLOAT32: int = 0
DTYPE_ITEMSIZE: dict[int, int] = {DTYPE_FLOAT32: 4}

# Exact 64-byte little-endian header:
#   magic[4], version, model_type, d_model, n_heads, n_layers, d_ff,
#   num_rules, num_edge_channels, dtype, num_tensors, reserved[5]
HEADER_STRUCT = struct.Struct("<4s15I")
assert HEADER_STRUCT.size == HEADER_SIZE

# Exact 128-byte little-endian tensor directory entry (naturally aligned in C++20):
#   name[64], ndim, shape[4], dtype, offset(u64), nbytes(u64), reserved[6]
TENSOR_NAME_MAX_BYTES: int = 64
MAX_TENSOR_DIMS: int = 4
TENSOR_ENTRY_STRUCT = struct.Struct("<64s6I2Q6I")
TENSOR_ENTRY_SIZE: int = 128
assert TENSOR_ENTRY_STRUCT.size == TENSOR_ENTRY_SIZE


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    """Round non-negative integer ``value`` up to the next multiple of ``alignment``."""
    if value < 0 or alignment <= 0:
        raise ValueError(f"Invalid align_up inputs: value={value}, alignment={alignment}.")
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


@dataclass(frozen=True)
class SdifHeader:
    """Decoded 64-byte .sdif v1 file header."""

    version: int
    model_type: int
    d_model: int
    n_heads: int
    n_layers: int
    d_ff: int
    num_rules: int
    num_edge_channels: int
    dtype: int
    num_tensors: int

    @classmethod
    def from_config(cls, config: DiTConfig, num_tensors: int) -> SdifHeader:
        if num_tensors <= 0:
            raise ValueError(f"num_tensors must be positive, got {num_tensors}.")
        return cls(
            version=SDIF_VERSION,
            model_type=MODEL_TYPE_TO_ID[config.model_type],
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_layers,
            d_ff=config.d_ff,
            num_rules=config.num_rules,
            num_edge_channels=config.num_edge_channels,
            dtype=DTYPE_FLOAT32,
            num_tensors=num_tensors,
        )

    def to_config(self) -> DiTConfig:
        if self.model_type not in ID_TO_MODEL_TYPE:
            raise ValueError(f"Unsupported .sdif model_type id: {self.model_type}.")
        return DiTConfig(
            model_type=ID_TO_MODEL_TYPE[self.model_type],
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            d_ff=self.d_ff,
            num_rules=self.num_rules,
            num_edge_channels=self.num_edge_channels,
            dropout=0.0,
        )

    def pack(self) -> bytes:
        return HEADER_STRUCT.pack(
            SDIF_MAGIC,
            self.version,
            self.model_type,
            self.d_model,
            self.n_heads,
            self.n_layers,
            self.d_ff,
            self.num_rules,
            self.num_edge_channels,
            self.dtype,
            self.num_tensors,
            0,
            0,
            0,
            0,
            0,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> SdifHeader:
        if len(raw) != HEADER_SIZE:
            raise ValueError(f"Expected {HEADER_SIZE}-byte .sdif header, got {len(raw)} bytes.")
        fields = HEADER_STRUCT.unpack(raw)
        magic = fields[0]
        if magic != SDIF_MAGIC:
            raise ValueError(f"Invalid .sdif magic {magic!r}; expected {SDIF_MAGIC!r}.")
        version = fields[1]
        if version != SDIF_VERSION:
            raise ValueError(
                f"Unsupported .sdif version {version}; expected {SDIF_VERSION}."
            )
        model_type = fields[2]
        if model_type not in ID_TO_MODEL_TYPE:
            raise ValueError(f"Unknown .sdif model_type id {model_type}.")
        dtype = fields[9]
        if dtype not in DTYPE_ITEMSIZE:
            raise ValueError(f"Unsupported .sdif dtype id {dtype}.")
        num_tensors = fields[10]
        if num_tensors <= 0:
            raise ValueError(f"Invalid .sdif num_tensors: {num_tensors}.")
        return cls(
            version=version,
            model_type=model_type,
            d_model=fields[3],
            n_heads=fields[4],
            n_layers=fields[5],
            d_ff=fields[6],
            num_rules=fields[7],
            num_edge_channels=fields[8],
            dtype=dtype,
            num_tensors=num_tensors,
        )


@dataclass(frozen=True)
class SdifTensorEntry:
    """Decoded 128-byte tensor directory entry inside a .sdif v1 file."""

    name: str
    shape: tuple[int, ...]
    dtype: int
    offset: int
    nbytes: int

    def pack(self) -> bytes:
        name_bytes = self.name.encode("utf-8")
        if not name_bytes or len(name_bytes) >= TENSOR_NAME_MAX_BYTES:
            raise ValueError(
                f"Tensor name {self.name!r} must be 1..{TENSOR_NAME_MAX_BYTES - 1} UTF-8 bytes."
            )
        ndim = len(self.shape)
        if ndim < 1 or ndim > MAX_TENSOR_DIMS:
            raise ValueError(
                f"Tensor {self.name!r} has ndim={ndim}; expected 1..{MAX_TENSOR_DIMS}."
            )
        if self.dtype not in DTYPE_ITEMSIZE:
            raise ValueError(f"Unsupported dtype id {self.dtype} for tensor {self.name!r}.")
        if self.offset < HEADER_SIZE or self.offset % ALIGNMENT != 0:
            raise ValueError(
                f"Tensor {self.name!r} offset {self.offset} is not {ALIGNMENT}-byte aligned."
            )
        expected_nbytes = math.prod(self.shape) * DTYPE_ITEMSIZE[self.dtype]
        if self.nbytes != expected_nbytes:
            raise ValueError(
                f"Tensor {self.name!r} nbytes {self.nbytes} != expected {expected_nbytes}."
            )
        padded_shape = list(self.shape) + [0] * (MAX_TENSOR_DIMS - ndim)
        return TENSOR_ENTRY_STRUCT.pack(
            name_bytes.ljust(TENSOR_NAME_MAX_BYTES, b"\x00"),
            ndim,
            padded_shape[0],
            padded_shape[1],
            padded_shape[2],
            padded_shape[3],
            self.dtype,
            self.offset,
            self.nbytes,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> SdifTensorEntry:
        if len(raw) != TENSOR_ENTRY_SIZE:
            raise ValueError(
                f"Expected {TENSOR_ENTRY_SIZE}-byte tensor entry, got {len(raw)} bytes."
            )
        fields = TENSOR_ENTRY_STRUCT.unpack(raw)
        raw_name: bytes = fields[0]
        name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
        if not name:
            raise ValueError("Encountered empty tensor name in .sdif directory.")
        ndim = fields[1]
        if ndim < 1 or ndim > MAX_TENSOR_DIMS:
            raise ValueError(
                f"Tensor {name!r} has invalid ndim={ndim}; expected 1..{MAX_TENSOR_DIMS}."
            )
        shape = tuple(int(fields[2 + i]) for i in range(ndim))
        if any(dim <= 0 for dim in shape):
            raise ValueError(f"Tensor {name!r} has non-positive dimension in shape {shape}.")
        dtype = fields[6]
        if dtype not in DTYPE_ITEMSIZE:
            raise ValueError(f"Tensor {name!r} has unsupported dtype id {dtype}.")
        offset = fields[7]
        nbytes = fields[8]
        if offset % ALIGNMENT != 0:
            raise ValueError(
                f"Tensor {name!r} offset {offset} is not {ALIGNMENT}-byte aligned."
            )
        expected_nbytes = math.prod(shape) * DTYPE_ITEMSIZE[dtype]
        if nbytes != expected_nbytes:
            raise ValueError(
                f"Tensor {name!r} nbytes {nbytes} does not match shape {shape} "
                f"(expected {expected_nbytes})."
            )
        return cls(
            name=name,
            shape=shape,
            dtype=dtype,
            offset=offset,
            nbytes=nbytes,
        )
