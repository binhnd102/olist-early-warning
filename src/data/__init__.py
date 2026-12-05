"""Data engineering pipelines (raw -> staging -> mart -> chronological splits)."""

from __future__ import annotations

from src.data.raw_to_staging import STAGE_TABLE_NAMES, run_raw_to_staging
from src.data.splits import (
    ChronologicalSplitConfig,
    ChronologicalSplits,
    SplitName,
    load_chronological_splits,
    save_chronological_splits,
    split_mart_chronologically,
)
from src.data.staging_to_mart import (
    build_mart_from_staging_tables,
    load_staging_tables,
    run_staging_to_mart,
)

__all__ = [
    "ChronologicalSplitConfig",
    "ChronologicalSplits",
    "STAGE_TABLE_NAMES",
    "SplitName",
    "build_mart_from_staging_tables",
    "load_chronological_splits",
    "load_staging_tables",
    "run_raw_to_staging",
    "run_staging_to_mart",
    "save_chronological_splits",
    "split_mart_chronologically",
]
