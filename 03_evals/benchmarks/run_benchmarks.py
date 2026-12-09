"""Stage 3 inference speed benchmark: PyTorch CPU vs C++20 Naive GEMM vs C++20 Optimized."""

from __future__ import annotations

import argparse
import html
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from continuous_ddpm.diffusion import sample_ddim
from dataset_pipeline.storage import DatasetStore
from export_sdif.exporter import load_model_from_sdif
from export_sdif.format_spec import HEADER_SIZE, SdifHeader
from masked_diffusion.diffusion import sample_masked
from rules.registry import encode_rule_mask
from solver_generator.board import grid_to_array

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLI_BIN = REPO_ROOT / "04_inference_cpp" / "build" / "sudoku-cli"
DEFAULT_DATA_DIR = REPO_ROOT / "01_data" / "artifacts"
DEFAULT_OUT_DIR = REPO_ROOT / "03_evals" / "reports"
EXPORTS_DIR = REPO_ROOT / "02_training" / "artifacts" / "exports"
SMOKE_DIR = REPO_ROOT / "02_training" / "artifacts"

_FALLBACK_PUZZLE = (
    "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
)

_FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def _resolve_benchmark_model(explicit: Path | None) -> tuple[Path, str]:
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Requested .sdif model not found: {resolved}")
        return resolved, "custom"

    exported = EXPORTS_DIR / "masked_dit.sdif"
    if exported.is_file():
        return exported, "trained_export"

    smoke = SMOKE_DIR / "smoke_masked" / "best.sdif"
    if smoke.is_file():
        return smoke, "smoke"

    raise FileNotFoundError(f"No .sdif model found for benchmarking ({exported} or {smoke}).")


def _read_sdif_metadata(sdif_path: Path) -> dict[str, Any]:
    with sdif_path.open("rb") as fh:
        raw = fh.read(HEADER_SIZE)
    header = SdifHeader.unpack(raw)
    cfg = header.to_config()
    return {
        "path": str(sdif_path),
        "file_size_bytes": sdif_path.stat().st_size,
        "model_type": cfg.model_type,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_layers": cfg.n_layers,
        "d_ff": cfg.d_ff,
        "num_tensors": header.num_tensors,
    }


def _load_sample_puzzle(data_dir: Path) -> tuple[str, tuple[str, ...]]:
    db_path = data_dir / "dataset.sqlite"
    store = DatasetStore(db_path)
    if store.exists():
        records = store.sample_for_benchmark(split="test", limit=1, stratified=False, seed=42)
        if records:
            return records[0].puzzle, tuple(records[0].rule_ids)
    return _FALLBACK_PUZZLE, ("classic",)


@torch.no_grad()
def benchmark_pytorch_cpu(
    sdif_path: Path,
    puzzle_str: str,
    rule_ids: Sequence[str],
    *,
    steps: int,
    iters: int,
    warmup: int = 2,
) -> dict[str, Any]:
    """Benchmark PyTorch CPU forward pass and full diffusion sampling on one puzzle."""
    model = load_model_from_sdif(sdif_path, map_location="cpu").eval()
    puzzle_arr = grid_to_array(puzzle_str)
    puzzle_t = torch.from_numpy(puzzle_arr[None, :]).to(dtype=torch.long)
    rule_t = torch.from_numpy(
        np.asarray(encode_rule_mask(rule_ids), dtype=np.float32)[None, :]
    )

    # Single forward-pass timing
    t_scalar = torch.tensor([0.5], dtype=torch.float32)
    if model.config.model_type == "masked":
        fwd_in: torch.Tensor = puzzle_t
    else:
        fwd_in = torch.zeros((1, 81, 19), dtype=torch.float32)

    for _ in range(max(1, warmup)):
        _ = model(fwd_in, t_scalar, rule_t)

    fwd_iters = max(iters, 10)
    t0 = time.perf_counter()
    for _ in range(fwd_iters):
        _ = model(fwd_in, t_scalar, rule_t)
    forward_ms = ((time.perf_counter() - t0) * 1000.0) / fwd_iters

    # Full diffusion solve timing
    def _run_once(seed: int) -> None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        if model.config.model_type == "masked":
            sample_masked(
                model,
                puzzle_t,
                rule_t,
                steps=steps,
                strategy="margin",
                temperature=0.0,
                constraint_guidance=False,
                generator=gen,
            )
        else:
            sample_ddim(
                model,
                puzzle_t,
                rule_t,
                steps=steps,
                eta=0.0,
                generator=gen,
            )

    for w in range(max(1, warmup)):
        _run_once(100 + w)

    solve_times_ms: list[float] = []
    for i in range(iters):
        s0 = time.perf_counter()
        _run_once(42 + i)
        solve_times_ms.append((time.perf_counter() - s0) * 1000.0)

    mean_ms = sum(solve_times_ms) / len(solve_times_ms)
    return {
        "backend": "pytorch_cpu",
        "label": "PyTorch CPU",
        "model_type": model.config.model_type,
        "steps": steps,
        "iters": iters,
        "forward_ms": round(forward_ms, 4),
        "ms_per_puzzle": round(mean_ms, 4),
        "puzzles_per_sec": round(1000.0 / mean_ms, 3) if mean_ms > 0.0 else 0.0,
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
    }


def _extract_number(mapping: dict[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, int | float) and float(val) > 0.0:
            return float(val)
    return None


def _parse_cpp_bench_json(stdout: str, stderr: str) -> dict[str, Any]:
    text = stdout.strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    raise RuntimeError(
        f"Could not parse JSON output from sudoku-cli --mode bench.\n"
        f"stdout:\n{stdout}\nstderr:\n{stderr}"
    )


def _extract_cpp_variant(
    raw: dict[str, Any],
    *,
    nested_keys: Sequence[str],
    flat_solve_keys: Sequence[str],
    flat_fwd_keys: Sequence[str],
    steps: int,
) -> tuple[float, float | None]:
    sub: dict[str, Any] | None = None
    for nk in nested_keys:
        cand = raw.get(nk)
        if isinstance(cand, dict):
            sub = cand
            break

    solve_keys = (
        "ms_per_puzzle",
        "solve_ms",
        "full_solve_ms",
        "avg_solve_ms",
        "solve_ms_mean",
        "latency_ms",
    )
    fwd_keys = ("forward_ms", "fwd_ms", "avg_forward_ms", "forward_ms_mean", "step_ms")

    fwd_ms = _extract_number(sub, fwd_keys) if sub is not None else None
    if fwd_ms is None:
        fwd_ms = _extract_number(raw, flat_fwd_keys)

    solve_ms = _extract_number(sub, solve_keys) if sub is not None else None
    if solve_ms is None:
        solve_ms = _extract_number(raw, flat_solve_keys)

    if solve_ms is None and fwd_ms is not None:
        solve_ms = fwd_ms * steps

    if solve_ms is None:
        raise RuntimeError(
            f"Missing latency fields for {nested_keys[0]} in sudoku-cli --mode bench JSON: {raw}"
        )
    return solve_ms, fwd_ms


def benchmark_cpp_cli(
    cli_bin: Path,
    sdif_path: Path,
    *,
    steps: int,
    iters: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run `sudoku-cli --mode bench` and extract Naive GEMM and Optimized GEMM metrics."""
    cmd = [
        str(cli_bin),
        "--mode",
        "bench",
        "--model",
        str(sdif_path),
        "--iters",
        str(iters),
        "--steps",
        str(steps),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=max(300.0, iters * 45.0),
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"sudoku-cli --mode bench failed (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )

    raw = _parse_cpp_bench_json(proc.stdout, proc.stderr)
    naive_solve_ms, naive_fwd_ms = _extract_cpp_variant(
        raw,
        nested_keys=("naive", "naive_gemm"),
        flat_solve_keys=("naive_solve_ms", "naive_ms_per_puzzle", "naive_full_solve_ms"),
        flat_fwd_keys=("naive_forward_ms", "naive_fwd_ms"),
        steps=steps,
    )
    opt_solve_ms, opt_fwd_ms = _extract_cpp_variant(
        raw,
        nested_keys=("blocked_omp", "optimized", "blocked", "fast"),
        flat_solve_keys=(
            "blocked_omp_solve_ms",
            "optimized_solve_ms",
            "blocked_solve_ms",
            "blocked_omp_ms_per_puzzle",
            "optimized_ms_per_puzzle",
        ),
        flat_fwd_keys=(
            "blocked_omp_forward_ms",
            "optimized_forward_ms",
            "blocked_forward_ms",
            "blocked_omp_fwd_ms",
        ),
        steps=steps,
    )

    naive_entry = {
        "backend": "cpp_naive_gemm",
        "label": "C++20 Naive GEMM",
        "steps": steps,
        "iters": iters,
        "forward_ms": round(naive_fwd_ms, 4) if naive_fwd_ms is not None else None,
        "ms_per_puzzle": round(naive_solve_ms, 4),
        "puzzles_per_sec": round(1000.0 / naive_solve_ms, 3),
    }
    opt_entry = {
        "backend": "cpp_optimized_gemm",
        "label": "C++20 Optimized (Blocked + OpenMP/SIMD)",
        "steps": steps,
        "iters": iters,
        "forward_ms": round(opt_fwd_ms, 4) if opt_fwd_ms is not None else None,
        "ms_per_puzzle": round(opt_solve_ms, 4),
        "puzzles_per_sec": round(1000.0 / opt_solve_ms, 3),
    }
    return naive_entry, opt_entry, raw


def render_speedup_svg(
    *,
    entries: Sequence[dict[str, Any]],
    model_meta: dict[str, Any],
    steps: int,
    width: int = 920,
    height: int = 400,
) -> str:
    """Render a zero-dependency dual-panel SVG chart (Latency ms/puzzle + Speedup x)."""
    esc = html.escape
    colors = ("#64748b", "#f97316", "#2563eb")
    short_labels = {
        "pytorch_cpu": "PyTorch CPU",
        "cpp_naive_gemm": "C++20 Naive\nGEMM",
        "cpp_optimized_gemm": "C++20 Optimized\n(Blocked+OMP)",
    }

    pad_t, pad_b = 88, 68
    pad_l, pad_r, mid_gap = 68, 28, 72
    panel_w = (width - pad_l - pad_r - mid_gap) / 2.0
    panel_h = height - pad_t - pad_b

    title = "Stage 3 Inference Speed Benchmark: PyTorch CPU vs C++20 Engine"
    subtitle = (
        f"Model: {Path(model_meta['path']).name} "
        f"(d_model={model_meta['d_model']}, layers={model_meta['n_layers']}, "
        f"heads={model_meta['n_heads']}) | {steps} diffusion steps"
    )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff" rx="10"/>',
        f'  <text x="{pad_l}" y="30" font-family="{_FONT}" font-size="17" font-weight="700" '
        f'fill="#0f172a">{esc(title)}</text>',
        f'  <text x="{pad_l}" y="50" font-family="{_FONT}" font-size="12" '
        f'fill="#475569">{esc(subtitle)}</text>',
    ]

    lat_vals = [float(e["ms_per_puzzle"]) for e in entries]
    spd_vals = [float(e["speedup_vs_pytorch"]) for e in entries]

    panels = [
        (
            pad_l,
            "Latency (ms / puzzle, lower is better)",
            lat_vals,
            max(lat_vals, default=1.0) * 1.18,
            "ms",
        ),
        (
            pad_l + panel_w + mid_gap,
            "Speedup vs PyTorch CPU (higher is better)",
            spd_vals,
            max(max(spd_vals, default=1.0) * 1.2, 1.5),
            "x",
        ),
    ]

    n_bars = max(1, len(entries))
    slot_w = panel_w / n_bars
    bar_w = min(78.0, slot_w * 0.56)

    for px, p_title, vals, ceiling, unit in panels:
        ceiling = max(ceiling, 1e-3)
        parts.append(
            f'  <text x="{px + panel_w / 2.0:.1f}" y="{pad_t - 12:.1f}" text-anchor="middle" '
            f'font-family="{_FONT}" font-size="13" font-weight="700" fill="#0f172a">'
            f"{esc(p_title)}</text>"
        )
        parts.append(
            f'  <rect x="{px:.1f}" y="{pad_t}" width="{panel_w:.1f}" height="{panel_h}" '
            f'fill="#f8fafc" stroke="#e2e8f0" stroke-width="1" rx="4"/>'
        )

        for i in range(5):
            frac = i / 4.0
            y = pad_t + panel_h - frac * panel_h
            tick_val = ceiling * frac
            parts.append(
                f'  <line x1="{px:.1f}" y1="{y:.1f}" x2="{px + panel_w:.1f}" y2="{y:.1f}" '
                f'stroke="#e2e8f0" stroke-width="1" '
                f'stroke-dasharray="{"none" if i == 0 else "3,3"}"/>'
            )
            tick_txt = f"{tick_val:.1f}" if ceiling < 10.0 else f"{tick_val:.0f}"
            parts.append(
                f'  <text x="{px - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" '
                f'font-family="{_FONT}" font-size="11" fill="#475569">{tick_txt}</text>'
            )

        for idx, (entry, val) in enumerate(zip(entries, vals, strict=True)):
            color = colors[idx % len(colors)]
            cx = px + (idx + 0.5) * slot_w
            bx = cx - bar_w / 2.0
            bh = max(2.0, (val / ceiling) * panel_h)
            by = pad_t + panel_h - bh
            parts.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'fill="{color}" rx="4"/>'
            )
            val_label = f"{val:.2f} {unit}" if unit == "ms" else f"{val:.2f}x"
            parts.append(
                f'  <text x="{cx:.1f}" y="{max(pad_t + 14.0, by - 7.0):.1f}" '
                f'text-anchor="middle" font-family="{_FONT}" font-size="11.5" '
                f'font-weight="700" fill="#0f172a">{esc(val_label)}</text>'
            )
            if unit == "x":
                pps = float(entry["puzzles_per_sec"])
                parts.append(
                    f'  <text x="{cx:.1f}" y="{pad_t + panel_h + 48:.1f}" text-anchor="middle" '
                    f'font-family="{_FONT}" font-size="10" fill="#475569">'
                    f"{pps:.1f} puz/s</text>"
                )

            label = short_labels.get(entry["backend"], entry["label"])
            for line_i, line in enumerate(label.split("\n")):
                parts.append(
                    f'  <text x="{cx:.1f}" y="{pad_t + panel_h + 18 + line_i * 14:.1f}" '
                    f'text-anchor="middle" font-family="{_FONT}" font-size="11" '
                    f'font-weight="600" fill="#0f172a">{esc(line)}</text>'
                )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def format_markdown_table(summary: dict[str, Any]) -> str:
    meta = summary["metadata"]
    model = meta["model"]
    entries = summary["results"]
    lines = [
        "# Stage 3 Inference Speed Benchmark",
        "",
        f"- **Timestamp (UTC):** `{meta['created_at']}`",
        f"- **Model:** `{Path(model['path']).name}` (`{model['source']}`, "
        f"`d_model={model['d_model']}`, `n_layers={model['n_layers']}`, "
        f"`n_heads={model['n_heads']}`, `{model['file_size_bytes'] / 1e6:.2f} MB`)",
        f"- **Diffusion Steps:** `{meta['steps']}` | **Iterations:** `{meta['iters']}`",
        f"- **Host:** `{meta['platform']}` (`cpu_count={meta['cpu_count']}`, "
        f"`torch_threads={meta['torch_num_threads']}`)",
        "",
        "| Engine | Forward Pass (ms) | Full Solve (ms/puzzle) | Throughput (puzzles/sec) | "
        "Speedup vs PyTorch | Speedup vs C++ Naive |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for e in entries:
        fwd = f"{e['forward_ms']:.3f}" if e.get("forward_ms") is not None else "n/a"
        vs_naive = (
            f"{e['speedup_vs_naive']:.2f}x" if e.get("speedup_vs_naive") is not None else "n/a"
        )
        lines.append(
            f"| {e['label']} | {fwd} | {e['ms_per_puzzle']:.3f} | {e['puzzles_per_sec']:.2f} "
            f"| {e['speedup_vs_pytorch']:.2f}x | {vs_naive} |"
        )
    lines.extend(["", "![Inference Speedup Chart](speedup_chart.svg)", ""])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_benchmarks",
        description="Benchmark PyTorch CPU vs C++20 Naive GEMM vs C++20 Optimized GEMM.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to .sdif model (defaults to exports/masked_dit.sdif, else smoke_masked).",
    )
    parser.add_argument(
        "--cli-bin",
        type=Path,
        default=DEFAULT_CLI_BIN,
        help="Path to compiled C++20 sudoku-cli binary.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing Stage 1 dataset.sqlite.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for JSON, Markdown table, and SVG chart.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=32,
        help="Number of diffusion sampling steps per puzzle (default: 32).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=10,
        help="Number of timed iterations per backend (default: 10).",
    )
    parser.add_argument(
        "--allow-missing-cpp",
        action="store_true",
        help="Run PyTorch CPU benchmark only if sudoku-cli binary is not built yet.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.steps < 1 or args.iters < 1:
        raise ValueError("--steps and --iters must be >= 1.")

    model_path, model_source = _resolve_benchmark_model(args.model)
    model_meta = {**_read_sdif_metadata(model_path), "source": model_source}
    puzzle_str, rule_ids = _load_sample_puzzle(args.data_dir.expanduser().resolve())

    print(
        f"[bench] Benchmarking {model_path.name} ({model_source}, "
        f"d_model={model_meta['d_model']}, layers={model_meta['n_layers']}) "
        f"for steps={args.steps}, iters={args.iters}..."
    )
    py_entry = benchmark_pytorch_cpu(
        model_path,
        puzzle_str,
        rule_ids,
        steps=args.steps,
        iters=args.iters,
    )

    entries: list[dict[str, Any]] = [py_entry]
    raw_cpp_bench: dict[str, Any] | None = None

    cli_bin = args.cli_bin.expanduser().resolve()
    if cli_bin.is_file():
        naive_entry, opt_entry, raw_cpp_bench = benchmark_cpp_cli(
            cli_bin,
            model_path,
            steps=args.steps,
            iters=args.iters,
        )
        entries.extend([naive_entry, opt_entry])
    elif args.allow_missing_cpp:
        print(
            f"[warn] C++20 sudoku-cli not found at {cli_bin}; recording PyTorch CPU only.",
            file=sys.stderr,
        )
    else:
        raise FileNotFoundError(
            f"C++20 sudoku-cli not found at {cli_bin}. Build 04_inference_cpp first "
            "or pass --allow-missing-cpp."
        )

    py_ms = float(py_entry["ms_per_puzzle"])
    naive_ms = next(
        (float(e["ms_per_puzzle"]) for e in entries if e["backend"] == "cpp_naive_gemm"),
        None,
    )
    for entry in entries:
        cur_ms = float(entry["ms_per_puzzle"])
        entry["speedup_vs_pytorch"] = round(py_ms / cur_ms, 3) if cur_ms > 0.0 else 0.0
        entry["speedup_vs_naive"] = (
            round(naive_ms / cur_ms, 3) if (naive_ms is not None and cur_ms > 0.0) else None
        )

    summary: dict[str, Any] = {
        "metadata": {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "steps": args.steps,
            "iters": args.iters,
            "cli_bin": str(cli_bin) if cli_bin.is_file() else None,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "model": model_meta,
        },
        "results": entries,
        "raw_cpp_bench": raw_cpp_bench,
    }

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "benchmark_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    svg_path = out_dir / "speedup_chart.svg"
    svg_path.write_text(
        render_speedup_svg(entries=entries, model_meta=model_meta, steps=args.steps),
        encoding="utf-8",
    )

    md_text = format_markdown_table(summary)
    md_path = out_dir / "BENCHMARK_REPORT.md"
    md_path.write_text(md_text, encoding="utf-8")

    print()
    print(md_text)
    print(f"[bench] Wrote JSON:   {json_path}")
    print(f"[bench] Wrote Chart:  {svg_path}")
    print(f"[bench] Wrote Report: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
