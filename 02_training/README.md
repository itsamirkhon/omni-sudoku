# Stage 2: Rule-Conditioned Diffusion Training & `.sdif` Export

This directory implements the shared Graph-Biased Diffusion Transformer (`SudokuDiT`), both diffusion formulations (**Masked Discrete Diffusion** and **Continuous Self-Conditioned DDPM/DDIM**), the training runner, Google Colab L4 notebook, and the C++20-friendly `.sdif` v1 binary weight exporter.

## Package Layout

- `backbone/`: `DiTConfig`, `make_config`, `build_batch_edge_tensor`, `RMSNorm`, `SinusoidalTimeEmbedding`, `DiTBlock`, `SudokuDiT`
- `masked_diffusion/`: Masked discrete corruption, time-weighted cross-entropy loss, and iterative unmasking sampler (`margin`, `confidence`, `entropy`, `random`, optional peer constraint guidance)
- `continuous_ddpm/`: Continuous one-hot (`+1/-1`) cosine schedule DDPM with self-conditioning and deterministic/stochastic DDIM sampler
- `export_sdif/`: `.sdif` v1 binary spec, lossless `float32` exporter/loader, deterministic `parity_fixture.json` generator, and `sudoku-export-sdif` CLI
- `train_runner/`: `SudokuNPZDataset` (with on-the-fly `D4 x S9` rule-preserving augmentation), EMA + AMP trainer (`sudoku-train`), and Stage 1 `benchmark_bridge.py`
- `weight_space/`: Mechanistic weight diagnosis (`inspect_weights.py`), surgical Rank-9 peer-suppression edit (`surgical_edit.py`), from-scratch CSP weight compiler (`compile_wsp.py`), and blind 3-way evaluator (`eval_surgical.py`)
- `notebooks/train_colab.ipynb`: End-to-end Google Colab L4 notebook
- `artifacts/exports/`: Trained 120-epoch `.sdif` weights (`masked_dit.sdif`, `continuous_ddpm.sdif`, `masked_dit_surgical.sdif`, `wsp_masked.sdif`) and PyTorch parity fixtures (`*_parity_fixture.json`)

## Quick Local Usage

```bash
# Install with PyTorch (CPU or CUDA wheel)
uv pip install -e ".[train,dev]"

# Fast local smoke runs (tiny model, 2 epochs)
sudoku-train --model masked --preset smoke --data-dir 01_data/artifacts --out-dir 02_training/artifacts/smoke_masked
sudoku-train --model continuous --preset smoke --data-dir 01_data/artifacts --out-dir 02_training/artifacts/smoke_continuous

# Re-export a checkpoint manually to .sdif + C++20 parity fixture
sudoku-export-sdif \
  --checkpoint 02_training/artifacts/smoke_masked/best.pt \
  --out 02_training/artifacts/smoke_masked/best.sdif \
  --parity-out 02_training/artifacts/smoke_masked/parity_fixture.json

# Evaluate exported .sdif through the Stage 1 benchmark harness
SDIF_MODEL_PATH=02_training/artifacts/smoke_masked/best.sdif DIFFUSION_STEPS=16 \
  sudoku-eval --adapter python_script \
  --script 02_training/train_runner/benchmark_bridge.py \
  --model-name "Masked-DiT" --split test --limit 50
```

## Google Colab L4 Training

1. Open `02_training/notebooks/train_colab.ipynb` in Google Colab and select an **L4 GPU** runtime (`bf16` supported).
2. Mount Google Drive in Cell 1 so dataset artifacts, checkpoints (`latest.pt`, `best.pt`), and exported `.sdif` weights persist across sessions.
3. Install the repo with `pip install -e ".[hf]"` (reusing Colab's preinstalled CUDA PyTorch).
4. Build or reuse `--profile full` dataset files (`train.npz`, `val.npz`, `test.npz`), then train both models with `--preset colab-l4` (`base` config: `d_model=192`, `n_heads=6`, `n_layers=8`, `d_ff=768`, 60 epochs, `batch_size=512`, cosine LR + EMA `0.999`).
5. Evaluate on `test` (including the OOD combo `classic+diagonal+anti_king`) via `benchmark_bridge.py` and download `masked_dit.sdif`, `continuous_ddpm.sdif`, and their `parity_fixture.json` files for Stage 3 C++20 inference.

## `.sdif` v1 Binary Format Specification

All integers and IEEE 754 `float32` payloads are **little-endian**. All tensor data offsets are **64-byte aligned** (`ALIGNMENT = 64`) for direct `mmap` and SIMD loads in C++20.

### 1. File Header (64 bytes, struct `<4s15I`)

| Offset | Type | Field | Notes |
|---:|---|---|---|
| `0` | `char[4]` | `magic` | `"SDIF"` (`0x53 0x44 0x49 0x46`) |
| `4` | `uint32` | `version` | `1` |
| `8` | `uint32` | `model_type` | `0 = masked`, `1 = continuous` |
| `12` | `uint32` | `d_model` | Hidden width (e.g. `192`) |
| `16` | `uint32` | `n_heads` | Attention heads (e.g. `6`) |
| `20` | `uint32` | `n_layers` | Number of `DiTBlock` layers (e.g. `8`) |
| `24` | `uint32` | `d_ff` | FFN intermediate width (e.g. `768`) |
| `28` | `uint32` | `num_rules` | `5` (`classic, diagonal, anti_king, anti_knight, hyper`) |
| `32` | `uint32` | `num_edge_channels` | `9` (aligned with `EDGE_CHANNEL_NAMES`) |
| `36` | `uint32` | `dtype` | `0 = float32` |
| `40` | `uint32` | `num_tensors` | Count of tensor directory entries |
| `44` | `uint32[5]` | `reserved` | Zero-filled (`0`) |

### 2. Tensor Directory (`num_tensors * 128` bytes, starting at offset `64`)

Each entry is 128 bytes (`<64s6I2Q6I`), naturally aligned in C++20 with zero struct padding:

| Offset | Type | Field | Notes |
|---:|---|---|---|
| `0` | `char[64]` | `name` | Null-padded UTF-8 parameter name (max 63 bytes) |
| `64` | `uint32` | `ndim` | `1..4` |
| `68` | `uint32[4]` | `shape` | Dimensions, zero-padded beyond `ndim` |
| `84` | `uint32` | `dtype` | `0 = float32` |
| `88` | `uint64` | `offset` | Byte offset from file start (`offset % 64 == 0`) |
| `96` | `uint64` | `nbytes` | Exact payload size (`prod(shape) * 4`) |
| `104` | `uint32[6]` | `reserved` | Zero-filled (`0`) |

### 3. Tensor Data Section

Starts at `align_up(64 + num_tensors * 128, 64)`. Each tensor payload is stored in C-contiguous `float32` order at its directory `offset` and zero-padded up to the next 64-byte boundary.

### 4. Exact C++20 Op Parity Notes

- **Edge Channels (9):** `self, same_row, same_col, same_box` gated by bit `0` (`classic`); `main_diag, anti_diag` by bit `1` (`diagonal`); `hyper_window` by bit `4` (`hyper`); `anti_king` by bit `2`; `anti_knight` by bit `3`.
- **`RMSNorm`:** `x / sqrt(mean(x^2) + 1e-6) * weight` computed in `float32`.
- **`SinusoidalTimeEmbedding`:** `freqs[i] = exp(-log(10000.0) * i / (d_model / 2))`, `args = (t * 1000.0) * freqs[i]`, output `[cos(args), sin(args)]`.
- **FFN Activation:** `GELU` tanh approximation (`F.gelu(x, approximate="tanh")`).
- **AdaLN-Zero:** `F.silu(cond)` projected by `adaLN` (`6 * d_model`) or `final_adaLN` (`2 * d_model`), modulating via `norm(x) * (1 + scale) + shift`.
