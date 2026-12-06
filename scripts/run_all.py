"""Single-command Docker entrypoint orchestrating the entire end-to-end pipeline -> output/."""

from __future__ import annotations

import time
from pathlib import Path

EXPECTED_RAW_CSVS: tuple[str, ...] = (
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
)


def verify_raw_data(raw_dir: Path) -> list[Path]:
    """Fail loud if any expected raw Olist CSV is missing."""
    missing = [name for name in EXPECTED_RAW_CSVS if not (raw_dir / name).is_file()]
    if missing:
        msg = (
            f"Missing {len(missing)} raw CSV(s) in {raw_dir} "
            f"(place the 9 Olist CSVs in data/raw/ or data/): {', '.join(missing)}"
        )
        raise FileNotFoundError(msg)
    return [raw_dir / name for name in EXPECTED_RAW_CSVS]


def resolve_raw_dir(data_root: Path = Path("data")) -> Path:
    """Resolve raw CSV folder: prefer data/raw/, fall back to data/ if CSVs sit at root."""
    for candidate in (data_root / "raw", data_root):
        if all((candidate / name).is_file() for name in EXPECTED_RAW_CSVS):
            return candidate
    verify_raw_data(data_root / "raw")
    return data_root / "raw"


def main() -> None:
    """Run full pipeline: staging -> mart -> splits -> 2-stage cascade & SHAP -> reports."""
    from scripts.collect_reports import main as collect_reports_main
    from scripts.run_cascade import main as run_cascade_main
    from scripts.run_mart import main as run_mart_main
    from scripts.run_splits import main as run_splits_main
    from scripts.run_staging import main as run_staging_main

    t0 = time.perf_counter()
    raw_dir = resolve_raw_dir(Path("data"))
    run_staging_main(["--raw-dir", str(raw_dir)])
    run_mart_main([])
    run_splits_main([])
    run_cascade_main([])
    collect_reports_main([])
    elapsed = time.perf_counter() - t0
    print(f"\n[run_all] Full end-to-end pipeline completed in {elapsed:.2f}s -> output/")


if __name__ == "__main__":
    main()
