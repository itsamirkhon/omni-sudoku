"""Rule-aware Sudoku benchmarking framework, adapters, metrics, and persistence."""

from benchmark_core.adapters import (
    ADAPTER_SCHEMAS,
    create_adapter,
    parse_predictions_bytes,
    sanitize_adapter_config,
)
from benchmark_core.metrics import EvaluatedItem, aggregate_metrics, evaluate_prediction
from benchmark_core.protocol import (
    BenchmarkTask,
    Prediction,
    SudokuModelAdapter,
    extract_grid_from_text,
)
from benchmark_core.runner import BenchmarkRunner
from benchmark_core.store import RunStore

__all__ = [
    "ADAPTER_SCHEMAS",
    "BenchmarkRunner",
    "BenchmarkTask",
    "EvaluatedItem",
    "Prediction",
    "RunStore",
    "SudokuModelAdapter",
    "aggregate_metrics",
    "create_adapter",
    "evaluate_prediction",
    "extract_grid_from_text",
    "parse_predictions_bytes",
    "sanitize_adapter_config",
]
