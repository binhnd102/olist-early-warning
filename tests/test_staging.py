"""TDD suite for raw -> staging ingestion, cleaning, deduplication, and fail-loud contracts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.contracts.exceptions import ContractViolationError, GrainMismatchError
from src.data.raw_to_staging import (
    STAGE_TABLE_NAMES,
    clean_category_translation,
    clean_customers,
    clean_geolocation,
    clean_order_items,
    clean_order_payments,
    clean_order_reviews,
    clean_orders,
    clean_products,
    clean_sellers,
    run_raw_to_staging,
)


def _write_mini_raw_csvs(raw_dir: Path) -> None:
    """Write a complete, realistic 9-file mini Olist dataset including known raw warts."""
    pd.DataFrame(
        {
            "geolocation_zip_code_prefix": [1037, 1037, 1037, 40010, 99999],
            "geolocation_lat": [-23.5456, -23.5460, 41.6140, -12.9714, 45.0659],  # 2 out-of-Brazil!
            "geolocation_lng": [-46.6392, -46.6388, -8.4116, -38.5014, 9.3415],
            "geolocation_city": ["sao paulo", "sao paulo", "sao paulo", "salvador", "bogus"],
            "geolocation_state": ["sp", "SP", "SP", "BA", "AL"],
        }
    ).to_csv(raw_dir / "olist_geolocation_dataset.csv", index=False)

    pd.DataFrame(
        {
            "product_category_name": ["cama_mesa_banho", "beleza_saude"],
            "product_category_name_english": ["bed_bath_table", "health_beauty"],
        }
    ).to_csv(raw_dir / "product_category_name_translation.csv", index=False)

    pd.DataFrame(
        {
            "customer_id": ["c1", "c2"],
            "customer_unique_id": ["u1", "u2"],
            "customer_zip_code_prefix": [1037, 99999],
            "customer_city": [" Sao Paulo ", "Unknown City"],
            "customer_state": ["sp", "al"],
        }
    ).to_csv(raw_dir / "olist_customers_dataset.csv", index=False)

    pd.DataFrame(
        {
            "seller_id": ["s1", "s2"],
            "seller_zip_code_prefix": [1037, 40010],
            "seller_city": ["sao paulo", "salvador"],
            "seller_state": ["sp", "ba"],
        }
    ).to_csv(raw_dir / "olist_sellers_dataset.csv", index=False)

    # Includes Olist raw typos ('lenght'), missing category, and untranslated 'pc_gamer'
    pd.DataFrame(
        {
            "product_id": ["p1", "p2", "p3"],
            "product_category_name": ["cama_mesa_banho", "pc_gamer", None],
            "product_name_lenght": [45.0, 30.0, None],
            "product_description_lenght": [250.0, 120.0, None],
            "product_photos_qty": [2.0, 1.0, None],
            "product_weight_g": [1500.0, 800.0, 200.0],
            "product_length_cm": [40.0, 20.0, None],
            "product_height_cm": [10.0, 10.0, None],
            "product_width_cm": [30.0, 15.0, None],
        }
    ).to_csv(raw_dir / "olist_products_dataset.csv", index=False)

    # Includes both delivered and canceled orders (no survivorship filter!)
    pd.DataFrame(
        {
            "order_id": ["o1", "o2"],
            "customer_id": ["c1", "c2"],
            "order_status": ["delivered", "canceled"],
            "order_purchase_timestamp": ["2018-03-01 10:00:00", "2018-03-02 11:30:00"],
            "order_approved_at": ["2018-03-01 10:15:00", None],
            "order_delivered_carrier_date": ["2018-03-03 14:00:00", None],
            "order_delivered_customer_date": ["2018-03-10 16:00:00", None],
            "order_estimated_delivery_date": ["2018-03-14 00:00:00", "2018-03-20 00:00:00"],
        }
    ).to_csv(raw_dir / "olist_orders_dataset.csv", index=False)

    pd.DataFrame(
        {
            "order_id": ["o1", "o1"],
            "order_item_id": [1, 2],
            "product_id": ["p1", "p2"],
            "seller_id": ["s1", "s2"],
            "shipping_limit_date": ["2018-03-05 10:15:00", "2018-03-06 10:15:00"],
            "price": [120.0, 80.0],
            "freight_value": [18.5, 12.0],
        }
    ).to_csv(raw_dir / "olist_order_items_dataset.csv", index=False)

    pd.DataFrame(
        {
            "order_id": ["o1", "o1"],
            "payment_sequential": [1, 2],
            "payment_type": ["credit_card", "voucher"],
            "payment_installments": [3, 1],
            "payment_value": [180.5, 50.0],
        }
    ).to_csv(raw_dir / "olist_order_payments_dataset.csv", index=False)

    # Multi-line comment + same review_id across 2 orders allowed when (review_id, order_id) unique
    pd.DataFrame(
        {
            "review_id": ["r1", "r1"],
            "order_id": ["o1", "o2"],
            "review_score": [5, 1],
            "review_comment_title": [None, "Late!"],
            "review_comment_message": [None, "Never arrived\r\nVery upset"],
            "review_creation_date": ["2018-03-11 00:00:00", "2018-03-21 00:00:00"],
            "review_answer_timestamp": ["2018-03-12 09:30:00", "2018-03-22 10:00:00"],
        }
    ).to_csv(raw_dir / "olist_order_reviews_dataset.csv", index=False)


def test_geolocation_deduplicates_zips_and_strips_out_of_brazil_coords(tmp_path: Path) -> None:
    _write_mini_raw_csvs(tmp_path)
    raw_geo = pd.read_csv(tmp_path / "olist_geolocation_dataset.csv")
    stg_geo = clean_geolocation(raw_geo)

    # Zip 99999 had ONLY Italy coords (45.06, 9.34) -> dropped; zip 01037 dropped Portugal ping
    assert list(stg_geo["geolocation_zip_code_prefix"]) == ["01037", "40010"]
    row_01037 = stg_geo.loc[stg_geo["geolocation_zip_code_prefix"] == "01037"].iloc[0]
    assert row_01037["geolocation_lat"] == pytest.approx(-23.5458)
    assert row_01037["geolocation_lng"] == pytest.approx(-46.6390)
    assert row_01037["geolocation_state"] == "SP"
    assert row_01037["ping_count"] == 2


def test_products_fixes_typos_patches_missing_translations_and_computes_volume(
    tmp_path: Path,
) -> None:
    _write_mini_raw_csvs(tmp_path)
    stg_cat = clean_category_translation(
        pd.read_csv(tmp_path / "product_category_name_translation.csv")
    )
    stg_prod = clean_products(pd.read_csv(tmp_path / "olist_products_dataset.csv"), stg_cat)

    assert "product_name_length" in stg_prod.columns
    assert "product_description_length" in stg_prod.columns
    assert "product_name_lenght" not in stg_prod.columns
    assert list(stg_prod["product_category_name_english"]) == [
        "bed_bath_table",
        "pc_gamer",
        "unknown",
    ]
    assert stg_prod.loc[stg_prod["product_id"] == "p1", "product_volume_cm3"].iloc[0] == 12000.0
    assert pd.isna(stg_prod.loc[stg_prod["product_id"] == "p3", "product_volume_cm3"].iloc[0])


def test_customers_and_sellers_preserve_exact_grain_on_geo_join(tmp_path: Path) -> None:
    _write_mini_raw_csvs(tmp_path)
    stg_geo = clean_geolocation(pd.read_csv(tmp_path / "olist_geolocation_dataset.csv"))
    stg_cust = clean_customers(pd.read_csv(tmp_path / "olist_customers_dataset.csv"), stg_geo)
    stg_sell = clean_sellers(pd.read_csv(tmp_path / "olist_sellers_dataset.csv"), stg_geo)

    assert len(stg_cust) == 2
    assert list(stg_cust["customer_zip_code_prefix"]) == ["01037", "99999"]
    assert stg_cust.loc[stg_cust["customer_id"] == "c1", "customer_state"].iloc[0] == "SP"
    # c2 had bogus out-of-Brazil zip 99999 -> row kept, coords cleanly NaN!
    assert pd.isna(stg_cust.loc[stg_cust["customer_id"] == "c2", "customer_lat"].iloc[0])

    assert len(stg_sell) == 2
    assert not stg_sell["seller_lat"].isna().any()


def test_orders_keeps_all_statuses_and_parses_timestamps(tmp_path: Path) -> None:
    _write_mini_raw_csvs(tmp_path)
    stg_ord = clean_orders(pd.read_csv(tmp_path / "olist_orders_dataset.csv"))
    assert len(stg_ord) == 2
    assert set(stg_ord["order_status"]) == {"delivered", "canceled"}
    assert pd.api.types.is_datetime64_any_dtype(stg_ord["order_purchase_timestamp"])
    assert pd.api.types.is_datetime64_any_dtype(stg_ord["order_estimated_delivery_date"])


def test_fail_loud_contracts_reject_duplicate_pk_and_invalid_values(tmp_path: Path) -> None:
    _write_mini_raw_csvs(tmp_path)

    # 1. Duplicate order_id -> GrainMismatchError
    bad_orders = pd.read_csv(tmp_path / "olist_orders_dataset.csv")
    dup_orders = pd.concat([bad_orders, bad_orders.iloc[[0]]], ignore_index=True)
    with pytest.raises(GrainMismatchError, match="Duplicate primary key"):
        clean_orders(dup_orders)

    # 2. Negative item price -> ContractViolationError
    bad_items = pd.read_csv(tmp_path / "olist_order_items_dataset.csv")
    bad_items.loc[0, "price"] = -5.0
    with pytest.raises(ContractViolationError, match="price"):
        clean_order_items(bad_items)

    # 3. Negative payment value -> ContractViolationError
    bad_pay = pd.read_csv(tmp_path / "olist_order_payments_dataset.csv")
    bad_pay.loc[0, "payment_value"] = -1.0
    with pytest.raises(ContractViolationError, match="payment_value"):
        clean_order_payments(bad_pay)

    # 4. Out-of-range review_score -> ContractViolationError
    bad_rev = pd.read_csv(tmp_path / "olist_order_reviews_dataset.csv")
    bad_rev.loc[0, "review_score"] = 6
    with pytest.raises(ContractViolationError, match="review_score"):
        clean_order_reviews(bad_rev)


def test_run_raw_to_staging_writes_all_nine_parquet_tables(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    staging_dir = tmp_path / "staging"
    raw_dir.mkdir()
    _write_mini_raw_csvs(raw_dir)

    manifest = run_raw_to_staging(raw_dir=raw_dir, staging_dir=staging_dir)
    assert set(manifest.keys()) == set(STAGE_TABLE_NAMES)
    for table_name in STAGE_TABLE_NAMES:
        parquet_path = staging_dir / f"{table_name}.parquet"
        assert parquet_path.is_file()
        df = pd.read_parquet(parquet_path)
        assert len(df) == manifest[table_name]
