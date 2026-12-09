"""Lossless .sdif v1 export/load and deterministic C++20 parity fixture generator."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from backbone.model import CONTINUOUS_INPUT_DIM, NUM_CELLS, NUM_DIGITS, SudokuDiT

from export_sdif.format_spec import (
    ALIGNMENT,
    DTYPE_FLOAT32,
    HEADER_SIZE,
    SDIF_VERSION,
    TENSOR_ENTRY_SIZE,
    SdifHeader,
    SdifTensorEntry,
    align_up,
)


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def export_model_to_sdif(model: SudokuDiT, output_path: str | Path) -> Path:
    """Serialize a SudokuDiT model to a 64-byte aligned float32 .sdif v1 binary file."""
    if not isinstance(model, SudokuDiT):
        raise TypeError(f"Expected SudokuDiT instance, got {type(model).__name__}.")

    target = Path(output_path)
    state_dict = model.state_dict()
    if not state_dict:
        raise ValueError("Cannot export SudokuDiT with an empty state_dict.")

    header = SdifHeader.from_config(model.config, num_tensors=len(state_dict))
    data_start = align_up(HEADER_SIZE + len(state_dict) * TENSOR_ENTRY_SIZE, ALIGNMENT)

    entries: list[SdifTensorEntry] = []
    blobs: list[bytes] = []
    cursor = data_start

    for name, tensor in state_dict.items():
        arr = np.ascontiguousarray(
            tensor.detach().cpu().to(dtype=torch.float32).numpy(),
            dtype="<f4",
        )
        raw = arr.tobytes(order="C")
        entry = SdifTensorEntry(
            name=name,
            shape=tuple(int(d) for d in arr.shape),
            dtype=DTYPE_FLOAT32,
            offset=cursor,
            nbytes=len(raw),
        )
        entries.append(entry)
        blobs.append(raw)
        cursor = align_up(cursor + len(raw), ALIGNMENT)

    buf = bytearray(cursor)
    buf[0:HEADER_SIZE] = header.pack()
    dir_pos = HEADER_SIZE
    for entry in entries:
        buf[dir_pos : dir_pos + TENSOR_ENTRY_SIZE] = entry.pack()
        dir_pos += TENSOR_ENTRY_SIZE

    for entry, raw in zip(entries, blobs, strict=True):
        buf[entry.offset : entry.offset + entry.nbytes] = raw

    _atomic_write_bytes(target, bytes(buf))
    return target


def load_model_from_sdif(
    sdif_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> SudokuDiT:
    """Load and validate a SudokuDiT model from a .sdif v1 binary file."""
    path = Path(sdif_path)
    if not path.is_file():
        raise FileNotFoundError(f".sdif file not found: {path}")

    raw = path.read_bytes()
    file_size = len(raw)
    if file_size < HEADER_SIZE:
        raise ValueError(
            f".sdif file {path} is truncated ({file_size} bytes < {HEADER_SIZE}-byte header)."
        )

    header = SdifHeader.unpack(raw[:HEADER_SIZE])
    dir_end = HEADER_SIZE + header.num_tensors * TENSOR_ENTRY_SIZE
    data_start = align_up(dir_end, ALIGNMENT)
    if file_size < data_start:
        raise ValueError(
            f".sdif file {path} is truncated ({file_size} bytes < directory end {data_start})."
        )

    config = header.to_config()
    model = SudokuDiT(config)
    expected_state = model.state_dict()

    loaded_state: dict[str, torch.Tensor] = {}
    for idx in range(header.num_tensors):
        start = HEADER_SIZE + idx * TENSOR_ENTRY_SIZE
        entry = SdifTensorEntry.unpack(raw[start : start + TENSOR_ENTRY_SIZE])
        if entry.name in loaded_state:
            raise ValueError(f"Duplicate tensor name {entry.name!r} in .sdif file {path}.")
        if entry.offset < data_start or entry.offset + entry.nbytes > file_size:
            raise ValueError(
                f"Tensor {entry.name!r} range [{entry.offset}, {entry.offset + entry.nbytes}) "
                f"is out of bounds for file size {file_size}."
            )
        if entry.name not in expected_state:
            raise ValueError(f"Unexpected tensor {entry.name!r} for {config.model_type} SudokuDiT.")
        expected_shape = tuple(expected_state[entry.name].shape)
        if entry.shape != expected_shape:
            raise ValueError(
                f"Shape mismatch for tensor {entry.name!r}: "
                f"file has {entry.shape}, model expects {expected_shape}."
            )

        arr = np.frombuffer(
            raw,
            dtype="<f4",
            count=entry.nbytes // 4,
            offset=entry.offset,
        ).reshape(entry.shape).copy()
        loaded_state[entry.name] = torch.from_numpy(arr)

    missing = set(expected_state.keys()) - set(loaded_state.keys())
    if missing:
        raise ValueError(f".sdif file {path} is missing tensors: {sorted(missing)}.")

    model.load_state_dict(loaded_state, strict=True)
    model.to(map_location)
    model.eval()
    return model


def _build_cpu_eval_copy(model: SudokuDiT) -> SudokuDiT:
    cpu_model = SudokuDiT(model.config)
    cpu_state = {
        k: v.detach().cpu().to(dtype=torch.float32).clone()
        for k, v in model.state_dict().items()
    }
    cpu_model.load_state_dict(cpu_state, strict=True)
    cpu_model.eval()
    return cpu_model


def export_parity_fixture(
    model: SudokuDiT,
    output_path: str | Path,
    seed: int = 42,
) -> Path:
    """Export a deterministic CPU float32 input->logits JSON fixture for C++20 verification."""
    if not isinstance(model, SudokuDiT):
        raise TypeError(f"Expected SudokuDiT instance, got {type(model).__name__}.")

    target = Path(output_path)
    cpu_model = _build_cpu_eval_copy(model)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Activate all 5 rule bits so all 9 edge-bias channels contribute to parity logits.
    rule_mask_list = [1, 1, 1, 1, 1]
    rule_mask = torch.tensor([rule_mask_list], dtype=torch.float32)

    t_val = float(np.float32(0.37))
    t_tensor = torch.tensor([t_val], dtype=torch.float32)

    # Deterministic puzzle with ~35% clues (digits 1..9) and ~65% blanks (0).
    clue_flags = torch.rand((NUM_CELLS,), generator=gen) < 0.35
    rand_digits = torch.randint(1, NUM_DIGITS + 1, (NUM_CELLS,), generator=gen)
    puzzle_tensor = torch.where(clue_flags, rand_digits, torch.zeros_like(rand_digits))
    puzzle_list = [int(v) for v in puzzle_tensor.tolist()]

    if model.config.model_type == "masked":
        x_tensor = puzzle_tensor.unsqueeze(0).to(dtype=torch.long)
        x_input_json: Any = puzzle_list
    else:
        clue_onehot = torch.full((NUM_CELLS, NUM_DIGITS), -1.0, dtype=torch.float32)
        for idx, digit in enumerate(puzzle_list):
            if digit > 0:
                clue_onehot[idx, digit - 1] = 1.0
            else:
                clue_onehot[idx].zero_()
        clue_mask = (puzzle_tensor > 0).to(dtype=torch.float32).unsqueeze(-1)
        noise = torch.randn((NUM_CELLS, NUM_DIGITS), generator=gen, dtype=torch.float32)
        x_t = torch.where(clue_mask > 0.5, clue_onehot, noise)
        self_cond = torch.randn(
            (NUM_CELLS, NUM_DIGITS), generator=gen, dtype=torch.float32
        ).clamp(-1.0, 1.0)
        x_single = torch.cat([x_t, self_cond, clue_mask], dim=-1)
        assert x_single.shape == (NUM_CELLS, CONTINUOUS_INPUT_DIM)
        x_tensor = x_single.unsqueeze(0)
        x_input_json = x_single.tolist()

    with torch.no_grad():
        logits = cpu_model(x_tensor, t_tensor, rule_mask).squeeze(0).cpu().to(dtype=torch.float32)

    fixture = {
        "sdif_version": SDIF_VERSION,
        "seed": int(seed),
        "model_type": model.config.model_type,
        "config": model.config.to_dict(),
        "rule_mask": rule_mask_list,
        "t": t_val,
        "puzzle": puzzle_list,
        "x_input": x_input_json,
        "logits": logits.tolist(),
    }
    payload = (json.dumps(fixture, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(target, payload)
    return target
