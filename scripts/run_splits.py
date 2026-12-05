"""CLI entrypoint: partition `mart_orders.parquet` into chronological train/val/test Parquets."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.data.splits import ChronologicalSplitConfig, save_chronological_splits


def main(argv: list[str] | None = None) -> None:
    """Create chronological train, val, and test Parquet files from the order mart."""
    parser = argparse.ArgumentParser(description="Create chronological train/val/test splits.")
    parser.add_argument("--mart-path", type=Path, default=Path("data/mart/mart_orders.parquet"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--val-start", type=str, default="2018-03-01")
    parser.add_argument("--test-start", type=str, default="2018-05-01")
    args = parser.parse_args(argv)

    cfg = ChronologicalSplitConfig(val_start=args.val_start, test_start=args.test_start)
    t0 = time.perf_counter()
    counts = save_chronological_splits(
        mart_path=args.mart_path,
        splits_dir=args.splits_dir,
        config=cfg,
    )
    elapsed = time.perf_counter() - t0
    total = sum(counts.values())

    print(f"[splits] Wrote chronological splits to {args.splits_dir} in {elapsed:.2f}s:")
    for name in ("train", "val", "test"):
        df = pd.read_parquet(args.splits_dir / f"{name}.parquet")
        ts = df[cfg.timestamp_col]
        angry = float(df["y_angry"].mean()) * 100.0
        pct = (counts[name] / total) * 100.0
        print(
            f"  - {name}.parquet: {counts[name]:,} rows ({pct:.1f}%) | "
            f"{ts.min().date()}..{ts.max().date()} | y_angry={angry:.2f}%"
        )


if __name__ == "__main__":
    main()
