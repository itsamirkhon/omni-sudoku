# Stage 3 Diffusion-Sudoku Evaluation & Ablation Report

## Run Configuration

- **Timestamp (UTC):** `2026-12-02T17:21:06+00:00`
- **Inference Engine:** `cpp`
- **Test Subset:** `60` stratified test puzzles (split=`test`, seed=`42`)
- **Masked-DiT:** `trained_export` (`d_model=192`, `n_layers=8`, `n_heads=6`, `22.18 MB`)
- **Continuous-DDPM:** `trained_export` (`d_model=192`, `n_layers=8`, `n_heads=6`, `22.19 MB`)

---

## Experiment 1 — Model Comparison (Masked-DiT vs Continuous-DDPM, steps=32)

### Overall, In-Distribution & OOD Summary

| Model | Subset | Count | Exact Solve (%) | Cell Acc (%) | Constraint Valid (%) | Clues Preserved (%) | Avg Conflicts | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Masked-DiT | Overall | 60 | 75.00 | 88.44 | 75.00 | 100.00 | 0.95 | 609.19 |
| Masked-DiT | In-Distribution (5 rules) | 52 | 75.00 | 88.79 | 75.00 | 100.00 | 0.96 | 614.90 |
| Masked-DiT | OOD (`classic+diagonal+anti_king`) | 8 | 75.00 | 86.20 | 75.00 | 100.00 | 0.88 | 572.08 |
| Continuous-DDPM | Overall | 60 | 63.33 | 82.63 | 63.33 | 100.00 | 1.33 | 645.27 |
| Continuous-DDPM | In-Distribution (5 rules) | 52 | 63.46 | 83.32 | 63.46 | 100.00 | 1.33 | 634.81 |
| Continuous-DDPM | OOD (`classic+diagonal+anti_king`) | 8 | 62.50 | 78.28 | 62.50 | 100.00 | 1.38 | 713.22 |

### Breakdown by Rule Family (5 ID + OOD)

| Rule Family | Count | Masked Solve (%) | Masked Cell Acc (%) | Cont. Solve (%) | Cont. Cell Acc (%) |
|---|---:|---:|---:|---:|---:|
| `classic` | 12 | 91.67 | 96.19 | 66.67 | 85.40 |
| `classic+anti_king` | 12 | 83.33 | 94.10 | 75.00 | 89.15 |
| `classic+anti_knight` | 12 | 58.33 | 80.51 | 66.67 | 83.08 |
| `classic+diagonal` | 8 | 62.50 | 78.85 | 37.50 | 72.64 |
| `classic+hyper` | 8 | 75.00 | 92.94 | 62.50 | 82.92 |
| `classic+diagonal+anti_king` *(OOD)* | 8 | 75.00 | 86.20 | 62.50 | 78.28 |

### Breakdown by Difficulty Tier

| Difficulty | Count | Masked Solve (%) | Masked Cell Acc (%) | Cont. Solve (%) | Cont. Cell Acc (%) |
|---|---:|---:|---:|---:|---:|
| `easy` | 15 | 100.00 | 100.00 | 100.00 | 100.00 |
| `medium` | 15 | 100.00 | 100.00 | 80.00 | 92.66 |
| `hard` | 15 | 53.33 | 83.91 | 40.00 | 72.69 |
| `extreme` | 15 | 46.67 | 73.68 | 33.33 | 70.10 |

![Model Comparison by Rule Family](model_comparison_by_rule.svg)

---

## Experiment 2 — Sampling Steps vs Accuracy Curve

| Steps | Masked Solve (%) | Masked Cell Acc (%) | Masked Latency (ms) | Cont. Solve (%) | Cont. Cell Acc (%) | Cont. Latency (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15.00 | 74.22 | 18.92 | 15.00 | 71.96 | 18.64 |
| 2 | 25.00 | 76.17 | 39.44 | 33.33 | 74.62 | 35.45 |
| 4 | 51.67 | 81.11 | 65.60 | 46.67 | 76.01 | 68.04 |
| 8 | 61.67 | 86.31 | 137.33 | 51.67 | 77.53 | 126.29 |
| 16 | 75.00 | 89.24 | 274.54 | 53.33 | 79.26 | 235.96 |
| 32 | 75.00 | 88.44 | 609.19 | 63.33 | 82.63 | 645.27 |
| 64 | 76.67 | 88.35 | 956.13 | 65.00 | 83.55 | 1014.74 |

![Sampling Steps vs Accuracy](steps_vs_accuracy.svg)

---

## Experiment 3 — Unmasking Strategy & Constraint Guidance Ablation (Masked-DiT, steps=32)

| Strategy | Constraint Guidance | Exact Solve (%) | Cell Acc (%) | Constraint Valid (%) | Clues Preserved (%) | Avg Conflicts | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `random` | No | 40.00 | 71.78 | 40.00 | 100.00 | 2.88 | 508.42 |
| `confidence` | No | 76.67 | 89.46 | 76.67 | 100.00 | 0.78 | 556.49 |
| `entropy` | No | 75.00 | 90.23 | 75.00 | 100.00 | 0.72 | 533.31 |
| `margin` | No | 75.00 | 88.44 | 75.00 | 100.00 | 0.95 | 609.19 |
| `margin` | Yes | 73.33 | 88.01 | 73.33 | 100.00 | 1.48 | 527.67 |

![Unmasking Strategy & Guidance Ablation](strategy_ablation.svg)
