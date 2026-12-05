"""Single-command Docker entrypoint orchestrating staging, mart, experiments, and output."""

from __future__ import annotations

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
        msg = f"Missing {len(missing)} raw CSV(s) in {raw_dir}: {', '.join(missing)}"
        raise FileNotFoundError(msg)
    return [raw_dir / name for name in EXPECTED_RAW_CSVS]


def main() -> None:
    """Run currently implemented pipeline stages (staging -> mart -> chronological splits)."""
    from scripts.run_mart import main as run_mart_main
    from scripts.run_splits import main as run_splits_main
    from scripts.run_staging import main as run_staging_main

    run_staging_main([])
    run_mart_main([])
    run_splits_main([])


if __name__ == "__main__":
    main()
