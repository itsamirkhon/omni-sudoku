# Stage 5 — Interactive Diffusion Sudoku Demo UI (`05_demo`)

Zero-build, self-contained vanilla HTML5 / CSS / ES2022 web application served directly by the native C++20 `sudoku-server` (`04_inference_cpp/build/sudoku-server`).

## Quick Start

From the project root, start `sudoku-server` pointing `--web-dir` to `05_demo` (it automatically loads `.env` when present so the 3-board `vs LLM` OpenRouter mode works out of the box):

```bash
./04_inference_cpp/build/sudoku-server \
  --masked 02_training/artifacts/exports/masked_dit.sdif \
  --continuous 02_training/artifacts/exports/continuous_ddpm.sdif \
  --web-dir 05_demo \
  --port 8080
```

Then open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser.

> If trained exports are not yet in `02_training/artifacts/exports/`, you can test against the smoke `.sdif` weights in `02_training/artifacts/smoke_masked/best.sdif` and `02_training/artifacts/smoke_continuous/best.sdif`.

## Files

- `index.html` — Semantic layout with `<meta name="color-scheme" content="dark light">` and accessible controls.
- `styles.css` — Responsive light/dark theme (`prefers-color-scheme` + `light-dark()` + manual override), visual rule geometry shading, peer highlights, heatmap overlays, and live probability bars.
- `app.js` — XSS-safe DOM renderer (zero `innerHTML`), rule peer & conflict engine, timeline playback controller, and live C++ REST client.
- `samples.json` — 14 curated, verified unique test puzzles extracted from `01_data/artifacts/dataset.sqlite` covering all 6 rule families:
  - `classic` (Easy, Medium, Hard, Extreme)
  - `classic+diagonal` (Easy, Hard)
  - `classic+anti_king` (Easy, Hard)
  - `classic+anti_knight` (Easy, Hard)
  - `classic+hyper` (Easy, Hard)
  - `classic+diagonal+anti_king` OOD combo (Easy, Hard)

## Features

- **3-Board Comparison & Single Model Modes:** Toggle **Compare**, **vs LLM**, or single-model view to run `Masked-DiT` vs `Continuous-DDPM` (`POST /api/compare`) and live OpenAI-compatible frontier LLM solving (`POST /api/llm`) on the exact same board and rules.
- **Interactive Puzzle Editor & Exact Validation:** Load presets, toggle variant rules (`diagonal`, `anti_king`, `anti_knight`, `hyper`), edit clues directly on the 9×9 grid (`1`–`9` / `Backspace`), paste/copy 81-char grid strings, and validate uniqueness via the C++ MRV exact solver (`POST /api/validate`).
- **Visual Rule Geometry & Peer Highlighting:** Shades diagonals for `diagonal` and the 4 Windoku 3×3 windows for `hyper`; hovering or focusing a cell distinguishes classic peers from variant-rule peers.
- **Step-by-Step Trajectory Player:** Play / Pause / Prev / Next / Scrubber (`t = T → 0`) with `0.5× / 1× / 2×` playback speed and newly revealed cell highlights at each step.
- **Analytical Overlays:** Toggle cell heatmaps for `Confidence max(p)`, `Entropy H(p)`, `Conflicts`, and `Exact Ref Diff`.
- **Live Cell Probability Inspector:** Click any cell on any board at any step `t` to view its live 9-digit probability distribution `p(d | x_t)` (dual paired bars in Side-by-Side mode), exact reference digit, confidence, entropy, and cell-level conflicts.
- **Sampler Controls & C++ Telemetry:** Steps `S` (`4..64`), unmasking strategy (`margin`, `confidence`, `entropy`, `random`), constraint guidance toggle, RNG seed, OpenMP thread count, model specs, and per-step / total C++ inference latency.

## Keyboard Shortcuts

- `1`–`9`: Set clue at selected cell (when Edit Clues is active or before running solve)
- `Backspace` / `Delete` / `0`: Clear clue at selected cell
- `↑` `↓` `←` `→`: Navigate cells on the 9×9 grid
- `Space`: Play / Pause diffusion trajectory animation
- `[` / `]`: Step backward / forward through trajectory

## Server API Contract

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/info` | Loaded Masked-DiT / Continuous-DDPM architecture metadata, OpenMP & thread count, default LLM status |
| `POST /api/solve` | Run single-model diffusion trajectory + exact reference check |
| `POST /api/compare` | Run both Masked-DiT & Continuous-DDPM trajectories + exact reference |
| `POST /api/llm` | Proxy puzzle + rule prompt to configured OpenAI-compatible LLM (`OPENROUTER_API_KEY` / `.env`) & validate output |
| `POST /api/validate` | Check clue validity, count solutions (up to 2), and return exact solution if unique |
