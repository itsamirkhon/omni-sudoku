# Stage 4: Zero-Dependency C++20 Inference Engine (`04_inference_cpp`)

Standalone C++20 inference engine, CLI, and HTTP/1.1 demo server for rule-conditioned `SudokuDiT` models exported in `.sdif` v1 format. Zero external ML runtimes, zero network downloads required to build.

## Structure

- `core/`: 64-byte aligned `Tensor`/`AlignedBuffer`, cache-blocked/register-tiled OpenMP GEMM (`linear_blocked_omp`, `matmul_blocked_omp`) + naive reference GEMM (`linear_naive`, `matmul_naive`), `rmsnorm`, `silu`, `gelu_tanh`, `softmax_rows`, `sinusoidal_time_embed`, and a self-contained JSON parser/serializer.
- `model/`: strict validating `.sdif` v1 binary loader (`sdif_loader.*`) and stateless thread-safe `SudokuDiT` forward pass for both `masked` and `continuous` models (`sudoku_dit.*`).
- `diffusion/`: 5-rule registry (`classic`, `diagonal`, `anti_king`, `anti_knight`, `hyper`), 9-channel edge graph tensor builder, rule-tagged conflict detector, bitmask MRV exact reference solver (`rules.*`), and `MaskedDiffusionSampler` + `ContinuousDDIMSampler` with full per-step probability trajectories (`samplers.*`).
- `cli/`: `sudoku-cli` supporting `--mode batch` (JSONL stdin/stdout compatible with Stage 1 `CLISubprocessAdapter`), `--mode parity` (PyTorch fixture verification `< 1e-4`), and `--mode bench` (`naive` vs `blocked_omp` forward & solve latency).
- `server/`: `sudoku-server` POSIX TCP HTTP/1.1 server strictly bound to `127.0.0.1` serving `../05_demo` static files (with canonical path traversal checks), JSON REST endpoints (`/api/info`, `/api/solve`, `/api/compare`, `/api/validate`, `/api/llm`), and safe `.env` / `--llm-*` subprocess `curl` proxy (no shell).
- `tests/`: unit tests and live PyTorch-to-C++20 parity tests registered with CTest.

## Build & Test

```bash
cmake -S 04_inference_cpp -B 04_inference_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build 04_inference_cpp/build -j
ctest --test-dir 04_inference_cpp/build --output-on-failure
```

## CLI Usage

> Examples below use the trained 120-epoch exports in `02_training/artifacts/exports/`. For quick smoke testing without trained weights, pass `02_training/artifacts/smoke_{masked,continuous}/best.sdif` and `parity_fixture.json`.

```bash
# PyTorch <-> C++20 parity check (exits 0 iff max_abs_diff < tol)
./04_inference_cpp/build/sudoku-cli --mode parity \
  --model 02_training/artifacts/exports/masked_dit.sdif \
  --fixture 02_training/artifacts/exports/masked_parity_fixture.json \
  --tol 1e-4

# Batch JSONL inference (Stage 1 CLISubprocessAdapter compatible)
echo '{"id":"demo","puzzle":"075009000010402078000000060240351000700000400000000000002005600060720014087004003","rules":["classic"]}' | \
  ./04_inference_cpp/build/sudoku-cli --mode batch \
    --model 02_training/artifacts/exports/masked_dit.sdif \
    --steps 32 --strategy margin --guidance 0

# Benchmark Naive vs Optimized (Cache-Blocked + OpenMP/SIMD) GEMM
./04_inference_cpp/build/sudoku-cli --mode bench \
  --model 02_training/artifacts/exports/masked_dit.sdif \
  --iters 20 --steps 32
```

## Interactive Demo Server

`sudoku-server` automatically reads `.env` (or `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, or `--llm-url` / `--llm-model` / `--llm-key`) to power `POST /api/llm`.

```bash
./04_inference_cpp/build/sudoku-server \
  --masked 02_training/artifacts/exports/masked_dit.sdif \
  --continuous 02_training/artifacts/exports/continuous_ddpm.sdif \
  --web-dir 05_demo \
  --port 8080
```
