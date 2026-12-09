# OmniSudoku

**Rule-Conditioned Diffusion Transformers with a Zero-Dependency C++20 Inference Engine**

Individual Project (`4-CPR-10-386`) · Amirkhon Abdunabiev (ID: `260563`) · Central Asian University · [GitHub Repository](https://github.com/itsamirkhon/omni-sudoku)

---

## Repository Layout

```text
.
├── 01_data/            # Stage 1: 5-rule graph compiler, MRV bitmask solver, leak-free SQLite/NPZ dataset, Explorer UI
├── 02_training/        # Stage 2: SudokuDiT (Masked + Continuous DDPM), A100/Colab trainer, .sdif v1 exporter, weight-space tools
├── 03_evals/           # Stage 3: PyTorch <-> C++20 parity tests, 60-puzzle ablations, CPU speed benchmarks, SVG reports
├── 04_inference_cpp/   # Stage 4: Zero-dependency ISO C++20 engine, AVX/OpenMP GEMM, sudoku-cli & REST sudoku-server
└── 05_demo/            # Stage 5: Interactive 3-board web UI (Masked-DiT vs Continuous-DDPM vs Frontier LLM)
```

## Key Verified Results

- **C++20 Inference Speedup (`32` steps, `6` OpenMP threads):**
  - Optimized C++20 (`Blocked+OMP`): **`577.8 ms / puzzle`** (**`50.8×`** faster than Naive C++20 GEMM at `29,341 ms`, **`1.86×`** faster than PyTorch CPU at `1,076 ms`).
- **Solve & Generalization Accuracy (`60` held-out test puzzles):**
  - `Masked-DiT`: **`75.0%`** overall solve (`100%` on Easy & Medium) and **`75.0%`** zero-shot solve on unseen OOD `classic+diagonal+anti_king` rules (`1.86×` faster locally than PyTorch CPU, `~140×` faster than cloud reasoning LLM `amazon/ergo-1.0` at `~81.1 s`).
- **PyTorch ↔ C++20 Parity:** `max |Δ| < 4.1e-5` across both `masked` and `continuous` `.sdif` exports.

## Quick Start

### 1. Python Environment & Dataset (`01_data`)

```bash
uv sync --python 3.12 --extra dev --extra train
.venv/bin/sudoku-build-data --profile quick
```

### 2. Build & Test the C++20 Engine (`04_inference_cpp`)

```bash
cmake -S 04_inference_cpp -B 04_inference_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build 04_inference_cpp/build -j
ctest --test-dir 04_inference_cpp/build --output-on-failure
```

### 3. Run All Checks (`01_data`, `02_training`, `03_evals`)

```bash
.venv/bin/ruff check 01_data 02_training 03_evals
.venv/bin/pytest -q
```

### 4. Launch the Live 3-Board Demo (`05_demo`)

Pre-trained production weights (`masked_dit.sdif` and `continuous_ddpm.sdif`) are bundled in `02_training/artifacts/exports/`, so `cmake`, `ctest`, `sudoku-cli`, and `sudoku-server` run immediately without retraining. Optionally copy `.env.example` to `.env` and add your OpenRouter API key to enable live frontier LLM comparison:

```bash
cp .env.example .env
./04_inference_cpp/build/sudoku-server \
  --masked 02_training/artifacts/exports/masked_dit.sdif \
  --continuous 02_training/artifacts/exports/continuous_ddpm.sdif \
  --web-dir 05_demo \
  --port 8080
```

Then open [http://127.0.0.1:8080](http://127.0.0.1:8080).

## Sample Inputs & Outputs (`sudoku-cli`)

### Valid Classic Puzzle (`--mode batch`)

```bash
echo '{"id":"sample_classic","puzzle":"390271040000609018000085920801000204573012896902800000007008000200000083480090150","rules":["classic"]}' | \
  ./04_inference_cpp/build/sudoku-cli --mode batch \
    --model 02_training/artifacts/exports/masked_dit.sdif \
    --steps 32 --strategy margin --guidance 0
```

Output (`exit 0`):

```json
{"conflicts":0,"id":"sample_classic","latency_ms":565.661,"solution":"398271645725649318614385927861957234573412896942836571137528469259164783486793152","valid":true}
```

### Invalid Grid Length Input

```bash
echo '{"id":"invalid_len","puzzle":"12345","rules":["classic"]}' | \
  ./04_inference_cpp/build/sudoku-cli --mode batch \
    --model 02_training/artifacts/exports/masked_dit.sdif \
    --steps 32
```

Output (`exit 1`):

```text
Error: Sudoku grid string must contain exactly 81 digits (got 5).
```

## Screenshots

### Stage 1: Dataset & Benchmark Explorer (`01_data`)
![Stage 1 Dataset and Benchmark Explorer — 1,000 puzzles ready, 0% data leakage verified](docs/screenshots/stage1_explorer.png)

### Stage 5: Interactive 3-Board Compare UI (`05_demo`)
![Stage 5 Interactive 3-Board Compare UI before solving](docs/screenshots/stage5_demo_compare.png)

### Stage 5: Live Solve & Trajectory / Probability Inspector
![Stage 5 Live Solve — Masked-DiT 591 ms vs Continuous-DDPM 539 ms, Valid Match, 32-step trajectory scrubber and R1C3 probability bars](docs/screenshots/stage5_demo_solved.png)

### Stage Documentation

- [01_data/README.md](01_data/README.md) — Rules taxonomy, anti-leakage `D4 x S9` hashing, SQLite/NPZ schema
- [02_training/README.md](02_training/README.md) — `SudokuDiT`, training recipes, `.sdif` v1 binary specification, `weight_space/`
- [03_evals/README.md](03_evals/README.md) — Parity suite, scientific ablations, CPU speed benchmarks, SVG reports
- [04_inference_cpp/README.md](04_inference_cpp/README.md) — C++20 modules, `sudoku-cli`, and `sudoku-server` REST API
- [05_demo/README.md](05_demo/README.md) — 3-board web UI features and keyboard shortcuts
