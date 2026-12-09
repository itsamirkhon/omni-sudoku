# Stage 3 Inference Speed Benchmark

- **Timestamp (UTC):** `2026-12-02T17:14:36+00:00`
- **Model:** `masked_dit.sdif` (`trained_export`, `d_model=192`, `n_layers=8`, `n_heads=6`, `22.18 MB`)
- **Diffusion Steps:** `32` | **Iterations:** `10`
- **Host:** `Linux-7.2.9-1-MANJARO-x86_64-with-glibc2.44` (`cpu_count=12`, `torch_threads=6`)

| Engine | Forward Pass (ms) | Full Solve (ms/puzzle) | Throughput (puzzles/sec) | Speedup vs PyTorch | Speedup vs C++ Naive |
|---|---:|---:|---:|---:|---:|
| PyTorch CPU | 34.021 | 1076.485 | 0.93 | 1.00x | 27.26x |
| C++20 Naive GEMM | 1012.130 | 29341.370 | 0.03 | 0.04x | 1.00x |
| C++20 Optimized (Blocked + OpenMP/SIMD) | 18.526 | 577.833 | 1.73 | 1.86x | 50.78x |

![Inference Speedup Chart](speedup_chart.svg)
