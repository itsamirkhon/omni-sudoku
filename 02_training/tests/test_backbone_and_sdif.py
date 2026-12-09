"""Behavioral tests for Stage 2 SudokuDiT backbone and .sdif v1 binary export."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from backbone.config import ID_TO_MODEL_TYPE, MODEL_TYPE_TO_ID, DiTConfig, make_config
from backbone.edge_graph import BASE_EDGE_MASKS, build_batch_edge_tensor
from backbone.model import SudokuDiT
from export_sdif.cli import main as export_sdif_cli_main
from export_sdif.exporter import (
    export_model_to_sdif,
    export_parity_fixture,
    load_model_from_sdif,
)
from export_sdif.format_spec import (
    ALIGNMENT,
    DTYPE_FLOAT32,
    HEADER_SIZE,
    SDIF_MAGIC,
    SDIF_VERSION,
    TENSOR_ENTRY_SIZE,
    SdifHeader,
    SdifTensorEntry,
)
from rules.registry import (
    DEFAULT_RULE_FAMILIES,
    OOD_RULE_COMBO,
    RULE_ORDER,
    compile_rule_graph,
    encode_rule_mask,
)


def test_dit_config_presets_and_validation() -> None:
    tiny_masked = make_config("masked", "tiny")
    assert tiny_masked == DiTConfig(
        model_type="masked",
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
    )
    assert tiny_masked.head_dim == 16
    assert tiny_masked.model_type_id == MODEL_TYPE_TO_ID["masked"]
    assert ID_TO_MODEL_TYPE[tiny_masked.model_type_id] == "masked"

    base_cont = make_config("continuous", "base")
    assert base_cont == DiTConfig(
        model_type="continuous",
        d_model=192,
        n_heads=6,
        n_layers=8,
        d_ff=768,
    )
    assert DiTConfig.from_dict(base_cont.to_dict()) == base_cont

    with pytest.raises(ValueError, match="model_type"):
        make_config("invalid", "tiny")
    with pytest.raises(ValueError, match="size"):
        make_config("masked", "huge")
    with pytest.raises(ValueError, match="divisible"):
        DiTConfig(d_model=64, n_heads=6)


def test_build_batch_edge_tensor_matches_compile_rule_graph_all_families() -> None:
    assert BASE_EDGE_MASKS.shape == (9, 81, 81)
    assert BASE_EDGE_MASKS.dtype == torch.float32

    all_families = [*DEFAULT_RULE_FAMILIES, OOD_RULE_COMBO, RULE_ORDER]
    masks_np = np.stack([encode_rule_mask(family) for family in all_families], axis=0)
    rule_masks = torch.from_numpy(masks_np)

    batched = build_batch_edge_tensor(rule_masks)
    assert batched.shape == (len(all_families), 9, 81, 81)
    assert batched.dtype == torch.float32
    assert batched.device == rule_masks.device

    for idx, family in enumerate(all_families):
        expected = compile_rule_graph(family).edge_tensor.astype(np.float32)
        np.testing.assert_array_equal(batched[idx].numpy(), expected)

    # Also verify float32 binary inputs and invalid shape rejection
    batched_float = build_batch_edge_tensor(rule_masks.to(dtype=torch.float32))
    assert torch.equal(batched, batched_float)

    with pytest.raises(ValueError, match="rule_masks"):
        build_batch_edge_tensor(torch.ones((2, 4), dtype=torch.float32))


@pytest.mark.parametrize("model_type", ["masked", "continuous"])
def test_sudoku_dit_forward_shapes_and_gradient_flow(model_type: str) -> None:
    torch.manual_seed(7)
    cfg = make_config(model_type, "tiny")
    model = SudokuDiT(cfg)

    bsz = 4
    t = torch.linspace(0.1, 0.9, steps=bsz)
    rule_masks = torch.from_numpy(
        np.stack(
            [
                encode_rule_mask(("classic",)),
                encode_rule_mask(("classic", "diagonal")),
                encode_rule_mask(("classic", "anti_knight")),
                encode_rule_mask(OOD_RULE_COMBO),
            ],
            axis=0,
        )
    ).to(dtype=torch.float32)

    if model_type == "masked":
        x = torch.randint(0, 10, (bsz, 81), dtype=torch.long)
    else:
        x = torch.randn((bsz, 81, 19), dtype=torch.float32)

    # Step 1: verify output shape, finite values, and AdaLN-Zero / stem / head grads
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    out = model(x, t, rule_masks)
    assert out.shape == (bsz, 81, 9)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

    loss = out.pow(2).mean()
    loss.backward()

    for name in ("pos_emb", "head.weight", "final_adaLN.weight", "blocks.0.adaLN.weight"):
        param = dict(model.named_parameters())[name]
        assert param.grad is not None
        assert param.grad.abs().sum().item() > 0.0

    # Step 2: once AdaLN gates move off 0, attention/edge-bias/FFN params must receive grads
    opt.step()
    opt.zero_grad()
    out2 = model(x, t, rule_masks)
    out2.pow(2).mean().backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad on step 2 for {name}"


def test_sudoku_dit_boundary_validation() -> None:
    masked = SudokuDiT(make_config("masked", "tiny"))
    t = torch.tensor([0.5, 0.5])
    rm = torch.ones((2, 5))

    with pytest.raises(ValueError, match="shape"):
        masked(torch.zeros((2, 80), dtype=torch.long), t, rm)
    with pytest.raises(ValueError, match="integer"):
        masked(torch.zeros((2, 81), dtype=torch.float32), t, rm)
    with pytest.raises(ValueError, match="Expected t"):
        masked(torch.zeros((2, 81), dtype=torch.long), torch.tensor([0.5]), rm)
    with pytest.raises(ValueError, match="rule_masks"):
        masked(torch.zeros((2, 81), dtype=torch.long), t, torch.ones((2, 4)))

    cont = SudokuDiT(make_config("continuous", "tiny"))
    with pytest.raises(ValueError, match="shape"):
        cont(torch.zeros((2, 81, 18), dtype=torch.float32), t, rm)
    with pytest.raises(ValueError, match="floating-point"):
        cont(torch.zeros((2, 81, 19), dtype=torch.long), t, rm)


@pytest.mark.parametrize("model_type", ["masked", "continuous"])
def test_sdif_lossless_roundtrip_and_binary_alignment(
    model_type: str, tmp_path: Path
) -> None:
    torch.manual_seed(123)
    model = SudokuDiT(make_config(model_type, "tiny"))
    # Perturb zero-initialized AdaLN and edge bias weights so every tensor is non-trivial
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    model.eval()

    sdif_path = tmp_path / f"{model_type}_tiny.sdif"
    returned_path = export_model_to_sdif(model, sdif_path)
    assert returned_path == sdif_path
    assert sdif_path.is_file()

    # Inspect raw binary header and 64-byte alignment of every tensor payload
    raw = sdif_path.read_bytes()
    assert len(raw) % ALIGNMENT == 0
    header = SdifHeader.unpack(raw[:HEADER_SIZE])
    assert header.version == SDIF_VERSION
    assert header.model_type == MODEL_TYPE_TO_ID[model_type]
    assert header.dtype == DTYPE_FLOAT32
    assert header.num_tensors == len(model.state_dict())

    for idx in range(header.num_tensors):
        start = HEADER_SIZE + idx * TENSOR_ENTRY_SIZE
        entry = SdifTensorEntry.unpack(raw[start : start + TENSOR_ENTRY_SIZE])
        assert entry.offset % ALIGNMENT == 0
        assert entry.offset + entry.nbytes <= len(raw)

    # Lossless weight round-trip (exact 0.0 max abs diff)
    loaded = load_model_from_sdif(sdif_path, map_location="cpu")
    assert loaded.config == model.config
    orig_sd = model.state_dict()
    loaded_sd = loaded.state_dict()
    assert list(orig_sd.keys()) == list(loaded_sd.keys())
    for key in orig_sd:
        max_diff = (orig_sd[key].float() - loaded_sd[key].float()).abs().max().item()
        assert max_diff == 0.0, f"Weight mismatch for {key}: {max_diff}"

    # Forward logit parity (< 1e-6)
    t = torch.tensor([0.25, 0.75], dtype=torch.float32)
    rm = torch.from_numpy(
        np.stack(
            [encode_rule_mask(OOD_RULE_COMBO), encode_rule_mask(RULE_ORDER)],
            axis=0,
        )
    ).to(dtype=torch.float32)
    if model_type == "masked":
        x = torch.randint(0, 10, (2, 81), dtype=torch.long)
    else:
        x = torch.randn((2, 81, 19), dtype=torch.float32)

    with torch.no_grad():
        logits_orig = model(x, t, rm)
        logits_loaded = loaded(x, t, rm)
    logit_diff = (logits_orig - logits_loaded).abs().max().item()
    assert logit_diff < 1e-6


def test_sdif_loader_rejects_corrupted_files(tmp_path: Path) -> None:
    model = SudokuDiT(make_config("masked", "tiny"))
    good_path = export_model_to_sdif(model, tmp_path / "good.sdif")
    good_bytes = good_path.read_bytes()

    # 1. Bad magic
    bad_magic = tmp_path / "bad_magic.sdif"
    bad_magic.write_bytes(b"NOPE" + good_bytes[4:])
    with pytest.raises(ValueError, match="magic"):
        load_model_from_sdif(bad_magic)

    # 2. Bad version
    bad_ver = tmp_path / "bad_ver.sdif"
    bad_ver.write_bytes(SDIF_MAGIC + struct.pack("<I", 99) + good_bytes[8:])
    with pytest.raises(ValueError, match="version"):
        load_model_from_sdif(bad_ver)

    # 3. Truncated payload (cut past trailing 64-byte alignment padding into last tensor)
    trunc = tmp_path / "trunc.sdif"
    trunc.write_bytes(good_bytes[:-64])
    with pytest.raises(ValueError, match="out of bounds"):
        load_model_from_sdif(trunc)

    # 4. Unaligned tensor offset in first directory entry
    unaligned_buf = bytearray(good_bytes)
    offset_pos = HEADER_SIZE + 88  # offset field inside entry 0
    orig_offset = struct.unpack_from("<Q", unaligned_buf, offset_pos)[0]
    struct.pack_into("<Q", unaligned_buf, offset_pos, orig_offset + 4)
    unaligned = tmp_path / "unaligned.sdif"
    unaligned.write_bytes(bytes(unaligned_buf))
    with pytest.raises(ValueError, match="aligned"):
        load_model_from_sdif(unaligned)


@pytest.mark.parametrize("model_type", ["masked", "continuous"])
def test_parity_fixture_and_cli_export(model_type: str, tmp_path: Path) -> None:
    torch.manual_seed(99)
    model = SudokuDiT(make_config(model_type, "tiny"))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.03)
    model.train()  # Verify parity export does NOT mutate caller's train mode

    # Direct API parity fixture test
    fixture_path = tmp_path / f"{model_type}_parity.json"
    export_parity_fixture(model, fixture_path, seed=42)
    assert model.training is True

    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert data["sdif_version"] == SDIF_VERSION
    assert data["model_type"] == model_type
    assert data["config"] == model.config.to_dict()
    assert len(data["rule_mask"]) == 5
    assert len(data["puzzle"]) == 81
    expected_logits = torch.tensor(data["logits"], dtype=torch.float32)
    assert expected_logits.shape == (81, 9)

    # CLI checkpoint -> .sdif + parity_fixture.json test
    ckpt_path = tmp_path / f"{model_type}.pt"
    torch.save(
        {
            "config": model.config.to_dict(),
            "ema_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    cli_sdif = tmp_path / f"cli_{model_type}.sdif"
    cli_parity = tmp_path / f"cli_{model_type}_parity.json"
    rc = export_sdif_cli_main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--out",
            str(cli_sdif),
            "--parity-out",
            str(cli_parity),
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    assert cli_sdif.is_file()
    assert cli_parity.is_file()

    # Re-run loaded .sdif model on the fixture input and verify logits match < 1e-6
    loaded = load_model_from_sdif(cli_sdif)
    cli_data = json.loads(cli_parity.read_text(encoding="utf-8"))
    if model_type == "masked":
        x = torch.tensor([cli_data["x_input"]], dtype=torch.long)
    else:
        x = torch.tensor([cli_data["x_input"]], dtype=torch.float32)
    t = torch.tensor([cli_data["t"]], dtype=torch.float32)
    rm = torch.tensor([cli_data["rule_mask"]], dtype=torch.float32)

    with torch.no_grad():
        recomputed = loaded(x, t, rm).squeeze(0)
    fixture_logits = torch.tensor(cli_data["logits"], dtype=torch.float32)
    assert (recomputed - fixture_logits).abs().max().item() < 1e-6
