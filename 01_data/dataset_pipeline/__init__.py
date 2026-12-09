"""Dataset pipeline: sources, anti-leakage GroupSplit builder, and SQLite/NPZ storage."""

from dataset_pipeline.builder import PROFILE_CONFIGS, BuildConfig, build_dataset
from dataset_pipeline.sources import (
    HF_CLASSIC_DATASET_ID,
    RawPuzzleItem,
    generate_rule_family_puzzles,
    load_hf_sudoku_extreme,
)
from dataset_pipeline.storage import (
    DatasetStore,
    PuzzleRecord,
    default_artifacts_dir,
    write_dataset_artifacts,
)

__all__ = [
    "BuildConfig",
    "DatasetStore",
    "HF_CLASSIC_DATASET_ID",
    "PROFILE_CONFIGS",
    "PuzzleRecord",
    "RawPuzzleItem",
    "build_dataset",
    "default_artifacts_dir",
    "generate_rule_family_puzzles",
    "load_hf_sudoku_extreme",
    "write_dataset_artifacts",
]
