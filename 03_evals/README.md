# Stage 3 — Parity Tests, Scientific Ablations & Speed Benchmarks (`03_evals`)

This directory verifies PyTorch ↔ C++20 numerical parity, runs reproducible scientific ablations across all 5 in-distribution Sudoku rule families + zero-shot OOD (`classic+diagonal+anti_king`), and benchmarks inference speed across PyTorch CPU, C++20 Naive GEMM, and C++20 Optimized (Cache-Blocked + OpenMP/SIMD).

All evaluation metrics reuse Stage 1 (`01_data/benchmark_core`) and Stage 2 (`02_training`) directly with zero duplicated metric logic, and all charts are generated as zero-dependency pure-Python SVGs.

## Directory Layout

- `03_evals/parity/test_cpp_parity.py` — Pytest suite checking `< 1e-4` PyTorch ↔ C++20 logit parity on both `masked` and `continuous` `.sdif` exports (smoke + trained exports when present) and end-to-end `sudoku-cli --mode batch` execution through Stage 1 `CLISubprocessAdapter` + `BenchmarkRunner`.
- `03_evals/ablations/run_ablations.py` — Runs Experiments 1–3 and generates `03_evals/reports/ablations_summary.json`, `03_evals/reports/EVAL_REPORT.md`, and publication-ready SVG charts.
- `03_evals/ablations/svg_charts.py` — Zero-dependency SVG chart primitives (grouped bars and dual-panel line curves).
- `03_evals/benchmarks/run_benchmarks.py` — Compares PyTorch CPU vs C++20 Naive GEMM vs C++20 Optimized GEMM and generates `03_evals/reports/benchmark_summary.json`, `03_evals/reports/BENCHMARK_REPORT.md`, and `03_evals/reports/speedup_chart.svg`.

## Prerequisites

Build the C++20 inference engine first (required for C++ parity, C++ speed benchmarks, and `--engine cpp`):

```bash
cmake -S 04_inference_cpp -B 04_inference_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build 04_inference_cpp/build -j
```

By default, all scripts automatically prefer real trained exports in `02_training/artifacts/exports/{masked_dit,continuous_ddpm}.sdif` when present, and otherwise fall back to smoke exports in `02_training/artifacts/smoke_{masked,continuous}/best.sdif`.

## 1. PyTorch ↔ C++20 Parity & Stage 1 Adapter Integration

```bash
.venv/bin/pytest 03_evals/parity -v
```

Tests automatically skip with a build hint if `04_inference_cpp/build/sudoku-cli` is not yet compiled, always verify both smoke exports, and automatically verify real trained exports whenever present in `02_training/artifacts/exports/`.

## 2. Scientific Ablations (Experiments 1–3)

Runs:
1. **Model Comparison:** Masked-DiT vs Continuous-DDPM across all 5 ID rule families, OOD (`classic+diagonal+anti_king`), and all 4 difficulty tiers (`easy`, `medium`, `hard`, `extreme`).
2. **Steps vs Accuracy Curve:** `steps in [1, 2, 4, 8, 16, 32, 64]` for Masked-DiT vs Continuous-DDPM.
3. **Unmasking Strategy & Guidance Ablation:** `random`, `confidence`, `entropy`, `margin`, and `margin + constraint_guidance`.

```bash
# Default: fast C++20 sudoku-cli backend (auto-falls back to Python if CLI not built)
.venv/bin/python 03_evals/ablations/run_ablations.py --limit 60

# Explicit full test split with C++20 backend
.venv/bin/python 03_evals/ablations/run_ablations.py --engine cpp --limit 0

# Explicit PyTorch CPU/CUDA fallback via Stage 2 benchmark_bridge
.venv/bin/python 03_evals/ablations/run_ablations.py --engine python --limit 60
```

Outputs in `03_evals/reports/`:
- `ablations_summary.json`
- `EVAL_REPORT.md`
- `model_comparison_by_rule.svg`
- `steps_vs_accuracy.svg`
- `strategy_ablation.svg`

## 3. Inference Speed Benchmarks

Compares `ms/puzzle`, `puzzles/sec`, and speedup ratio across PyTorch CPU, C++20 Naive GEMM, and C++20 Optimized (Cache-Blocked + OpenMP/SIMD):

```bash
.venv/bin/python 03_evals/benchmarks/run_benchmarks.py --steps 32 --iters 10

# Optional: benchmark a specific .sdif file
.venv/bin/python 03_evals/benchmarks/run_benchmarks.py --model 02_training/artifacts/exports/masked_dit.sdif --steps 32 --iters 20
```

Outputs in `03_evals/reports/`:
- `benchmark_summary.json`
- `BENCHMARK_REPORT.md`
- `speedup_chart.svg`

## Lint Check

```bash
.venv/bin/ruff check 03_evals
```
