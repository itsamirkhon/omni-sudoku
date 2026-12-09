# Stage 01: Multi-Variant Sudoku Data, Benchmark & Explorer

## Supported Rule Families

| Rule ID | Bit | Description |
| :--- | :---: | :--- |
| `classic` | 0 | Standard 9x9 rows, columns, and 3x3 boxes |
| `diagonal` | 1 | Main diagonal (`r == c`) and anti-diagonal (`r + c == 8`) each contain 1–9 |
| `anti_king` | 2 | No two cells a chess king's move apart share a digit |
| `anti_knight` | 3 | No two cells a chess knight's move apart share a digit |
| `hyper` | 4 | Four inner 3x3 Windoku windows each contain 1–9 |

**Out-of-Distribution (OOD) Rule Composition:** `classic+diagonal+anti_king` is held out strictly in the `test` split to evaluate compositional generalization.

## Anti-Leakage Guarantees

Every puzzle's solution is hashed under the full $D_4 \times S_9$ symmetry group (rotations, reflections, and digit relabelings) via `canonical_solution_hash`. Splitting uses a strict GroupSplit by `solution_canonical_hash`, guaranteeing:

- **0% train/val/test overlap** across symmetry-equivalent solutions (even across different rule families).
- **100% OOD isolation** (`classic+diagonal+anti_king` appears only in `test`).

## Artifacts (`01_data/artifacts/`)

- `dataset.sqlite`: Indexed SQLite store for interactive querying, auditing, and benchmark sampling.
- `train.npz`, `val.npz`, `test.npz`: Compact `uint8` tensors (`puzzles [N,81]`, `solutions [N,81]`, `rule_masks [N,5]`, `difficulty_ids [N]`, `clue_counts [N]`, `is_ood_rules [N]`) ready for discrete diffusion model training.
- `dataset_report.json`: Machine-readable dataset audit report.
- `runs.sqlite`: Persisted benchmark runs and per-puzzle predictions (secrets redacted).
