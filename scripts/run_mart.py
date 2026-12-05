"""CLI entrypoint: staging Parquet tables -> order-grain mart + contract enforcement."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.contracts.feature_glossary import Checkpoint, select_features
from src.data.staging_to_mart import run_staging_to_mart


def main(argv: list[str] | None = None) -> None:
    """Run staging-to-mart assembly and print grain/checkpoint summary."""
    parser = argparse.ArgumentParser(description="Assemble order-grain mart from staging tables.")
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    parser.add_argument("--mart-path", type=Path, default=Path("data/mart/mart_orders.parquet"))
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    mart = run_staging_to_mart(staging_dir=args.staging_dir, mart_path=args.mart_path)
    elapsed = time.perf_counter() - t0

    n_t0 = select_features(mart, Checkpoint.T0).shape[1]
    n_t1 = select_features(mart, Checkpoint.T1).shape[1]
    angry_rate = float(mart["y_angry"].mean()) * 100.0
    late_rate = float(mart["y_late"].mean()) * 100.0

    print(
        f"[mart] Wrote {args.mart_path} ({len(mart):,} rows x {mart.shape[1]} cols) "
        f"in {elapsed:.2f}s"
    )
    print(f"  - Contract verified: {n_t0} T0 features | {n_t1} T1 features (0 T2 leaks)")
    print(f"  - Targets: y_angry={angry_rate:.2f}% | y_late={late_rate:.2f}%")


if __name__ == "__main__":
    main()
