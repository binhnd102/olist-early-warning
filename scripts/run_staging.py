"""CLI entrypoint: raw CSVs -> cleaned Parquet staging tables."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.data.raw_to_staging import run_raw_to_staging


def main(argv: list[str] | None = None) -> None:
    """Run raw-to-staging ingestion across all 9 Olist sources."""
    parser = argparse.ArgumentParser(description="Build cleaned staging Parquet tables from raw.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    manifest = run_raw_to_staging(raw_dir=args.raw_dir, staging_dir=args.staging_dir)
    elapsed = time.perf_counter() - t0

    print(
        f"[staging] Wrote {len(manifest)} Parquet tables to {args.staging_dir} in {elapsed:.2f}s:"
    )
    for name, n_rows in manifest.items():
        print(f"  - {name}.parquet: {n_rows:,} rows")


if __name__ == "__main__":
    main()
