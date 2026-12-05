"""Data engineering pipelines (raw -> staging -> mart)."""

from __future__ import annotations

from src.data.raw_to_staging import STAGE_TABLE_NAMES, run_raw_to_staging
from src.data.staging_to_mart import (
    build_mart_from_staging_tables,
    load_staging_tables,
    run_staging_to_mart,
)

__all__ = [
    "STAGE_TABLE_NAMES",
    "build_mart_from_staging_tables",
    "load_staging_tables",
    "run_raw_to_staging",
    "run_staging_to_mart",
]
