"""PyTorch <-> C++20 `sudoku-cli` numerical parity and Stage 1 benchmark integration tests."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
from benchmark_core.adapters.cli_adapter import CLISubprocessAdapter
from benchmark_core.runner import BenchmarkRunner
from benchmark_core.store import RunStore
from dataset_pipeline.storage import DatasetStore
from export_sdif.exporter import export_parity_fixture, load_model_from_sdif

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLI_BIN = REPO_ROOT / "04_inference_cpp" / "build" / "sudoku-cli"
SMOKE_ARTIFACTS_DIR = REPO_ROOT / "02_training" / "artifacts"
EXPORTS_DIR = SMOKE_ARTIFACTS_DIR / "exports"
DATA_DB_PATH = REPO_ROOT / "01_data" / "artifacts" / "dataset.sqlite"

PARITY_TOL = 1e-4

_DIFF_RE = re.compile(r"max[_\s-]*abs[_\s-]*diff\s*[:=]\s*([0-9eE.+\-]+)", re.IGNORECASE)


def _locate_cli_binary() -> Path:
    if not DEFAULT_CLI_BIN.is_file():
        pytest.skip(
            f"C++20 sudoku-cli binary not built yet at {DEFAULT_CLI_BIN}. "
            "Build with: cmake -S 04_inference_cpp -B 04_inference_cpp/build "
            "-DCMAKE_BUILD_TYPE=Release && cmake --build 04_inference_cpp/build -j"
        )
    return DEFAULT_CLI_BIN


def _parse_max_abs_diff(stdout: str, stderr: str = "") -> float:
    """Extract numeric `max_abs_diff` from JSON or key=value text output."""
    combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part)
    for line in reversed(combined.splitlines()):
        stripped = line.strip()
        if not stripped or not stripped.startswith("{"):
            continue
        try:
            obj: Any = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            for key in ("max_abs_diff", "max_diff", "abs_diff"):
                val = obj.get(key)
                if isinstance(val, int | float):
                    return float(val)

    # Try parsing the full stdout as a multi-line JSON document.
    if stdout.strip().startswith("{"):
        try:
            obj = json.loads(stdout)
            if isinstance(obj, dict):
                for key in ("max_abs_diff", "max_diff", "abs_diff"):
                    val = obj.get(key)
                    if isinstance(val, int | float):
                        return float(val)
        except json.JSONDecodeError:
            pass

    match = _DIFF_RE.search(combined)
    if match is not None:
        return float(match.group(1))

    raise AssertionError(
        "Could not parse max_abs_diff from sudoku-cli --mode parity output.\n"
        f"stdout:\n{stdout}\nstderr:\n{stderr}"
    )


def _run_parity_check(cli_bin: Path, sdif_path: Path, fixture_path: Path) -> float:
    proc = subprocess.run(
        [
            str(cli_bin),
            "--mode",
            "parity",
            "--model",
            str(sdif_path),
            "--fixture",
            str(fixture_path),
            "--tol",
            f"{PARITY_TOL:.1e}",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"sudoku-cli --mode parity failed (exit {proc.returncode}) for {sdif_path.name}.\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    max_abs_diff = _parse_max_abs_diff(proc.stdout, proc.stderr)
    assert max_abs_diff < PARITY_TOL, (
        f"PyTorch <-> C++20 parity exceeded tolerance for {sdif_path.name}: "
        f"max_abs_diff={max_abs_diff:.3e} >= {PARITY_TOL:.1e}"
    )
    return max_abs_diff


def _find_export_fixture(model_kind: str, sdif_path: Path, tmp_path: Path) -> Path:
    """Locate companion parity fixture for an exported .sdif, or generate one deterministically."""
    candidates = [
        EXPORTS_DIR / f"{model_kind}_parity_fixture.json",
        EXPORTS_DIR / f"{sdif_path.stem}_parity_fixture.json",
        EXPORTS_DIR / f"{sdif_path.stem}_parity.json",
        sdif_path.with_suffix(".parity.json"),
    ]
    for path in candidates:
        if path.is_file():
            return path

    model = load_model_from_sdif(sdif_path, map_location="cpu")
    generated = tmp_path / f"{sdif_path.stem}_parity_fixture.json"
    export_parity_fixture(model, generated, seed=42)
    return generated


def _resolve_batch_model(model_kind: str) -> Path:
    export_name = "masked_dit.sdif" if model_kind == "masked" else "continuous_ddpm.sdif"
    exported = EXPORTS_DIR / export_name
    if exported.is_file():
        return exported
    smoke = SMOKE_ARTIFACTS_DIR / f"smoke_{model_kind}" / "best.sdif"
    if smoke.is_file():
        return smoke
    pytest.skip(f"No .sdif model found for {model_kind} (checked {exported} and {smoke}).")


@pytest.mark.parametrize("model_kind", ["masked", "continuous"])
def test_smoke_sdif_cpp_parity(model_kind: str) -> None:
    """Verify < 1e-4 logit parity on both smoke-trained masked and continuous .sdif exports."""
    cli_bin = _locate_cli_binary()
    smoke_dir = SMOKE_ARTIFACTS_DIR / f"smoke_{model_kind}"
    sdif_path = smoke_dir / "best.sdif"
    fixture_path = smoke_dir / "parity_fixture.json"

    assert sdif_path.is_file(), f"Missing smoke .sdif artifact: {sdif_path}"
    assert fixture_path.is_file(), f"Missing smoke parity fixture: {fixture_path}"

    max_abs_diff = _run_parity_check(cli_bin, sdif_path, fixture_path)
    assert max_abs_diff >= 0.0


@pytest.mark.parametrize(
    ("model_kind", "filename"),
    [
        ("masked", "masked_dit.sdif"),
        ("continuous", "continuous_ddpm.sdif"),
    ],
)
def test_trained_export_sdif_cpp_parity(
    model_kind: str,
    filename: str,
    tmp_path: Path,
) -> None:
    """Automatically verify < 1e-4 parity on real trained .sdif exports when present."""
    cli_bin = _locate_cli_binary()
    sdif_path = EXPORTS_DIR / filename
    if not sdif_path.is_file():
        pytest.skip(
            f"Real trained export not present at {sdif_path}; skipping export parity check."
        )

    fixture_path = _find_export_fixture(model_kind, sdif_path, tmp_path)
    max_abs_diff = _run_parity_check(cli_bin, sdif_path, fixture_path)
    assert max_abs_diff >= 0.0


@pytest.mark.parametrize("model_kind", ["masked", "continuous"])
def test_cpp_cli_batch_inside_stage1_benchmark_runner(
    model_kind: str,
    tmp_path: Path,
) -> None:
    """Verify sudoku-cli --mode batch works via Stage 1 CLISubprocessAdapter + BenchmarkRunner."""
    cli_bin = _locate_cli_binary()
    sdif_path = _resolve_batch_model(model_kind)
    assert DATA_DB_PATH.is_file(), f"Missing Stage 1 dataset SQLite DB: {DATA_DB_PATH}"

    cmd = [
        str(cli_bin),
        "--mode",
        "batch",
        "--model",
        str(sdif_path),
        "--steps",
        "8",
        "--seed",
        "42",
    ]
    if model_kind == "masked":
        cmd.extend(["--strategy", "margin", "--guidance", "0"])

    adapter = CLISubprocessAdapter(
        command=cmd,
        mode="jsonl",
        timeout_s=60.0,
        model_name=f"C++20 {model_kind} ({sdif_path.name})",
    )
    dataset_store = DatasetStore(DATA_DB_PATH)
    run_store = RunStore(tmp_path / "runs.sqlite")
    runner = BenchmarkRunner(dataset_store=dataset_store, run_store=run_store)

    run = runner.run_sync(
        adapter_type="cli_subprocess",
        adapter_config={"command": cmd, "mode": "jsonl"},
        model_name=adapter.model_name,
        adapter=adapter,
        split="test",
        limit=6,
        stratified=True,
        seed=42,
        batch_size=6,
    )

    assert run["status"] == "completed", f"BenchmarkRunner failed: {run.get('error')}"
    metrics = run["metrics"]
    assert metrics is not None
    overall = metrics["overall"]

    assert overall["count"] == 6
    assert overall["parse_success_rate"] == 1.0, (
        f"Expected 100% parse success rate, got {overall['parse_success_rate']}"
    )
    assert overall["clue_preservation_rate"] == 1.0, (
        f"Expected 100% clue preservation rate, got {overall['clue_preservation_rate']}"
    )
    assert overall["latency_ms_mean"] > 0.0
