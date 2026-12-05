"""Idempotent raw -> staging ingestion, cleaning, deduplication, and contract checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from scripts.run_all import verify_raw_data
from src.contracts.exceptions import ContractViolationError, GrainMismatchError

STAGE_TABLE_NAMES: tuple[str, ...] = (
    "geolocation",
    "category_translation",
    "customers",
    "sellers",
    "products",
    "orders",
    "order_items",
    "order_payments",
    "order_reviews",
)

# Bounding box covering mainland Brazil plus offshore islands (Fernando de Noronha / Trindade)
BRAZIL_LAT_MIN: float = -35.0
BRAZIL_LAT_MAX: float = 6.0
BRAZIL_LNG_MIN: float = -75.0
BRAZIL_LNG_MAX: float = -28.0

MISSING_CATEGORY_PATCHES: dict[str, str] = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "portable_kitchen_and_food_preparers",
}


def _require_columns(df: pd.DataFrame, required: tuple[str, ...], table: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        msg = f"[{table}] Missing required column(s): {', '.join(missing)}"
        raise ContractViolationError(msg)


def _assert_unique_pk(df: pd.DataFrame, keys: list[str], table: str) -> None:
    for key in keys:
        if df[key].isna().any():
            msg = f"[{table}] Null value found in primary key column '{key}'"
            raise ContractViolationError(msg)
    dup_count = int(df.duplicated(subset=keys).sum())
    if dup_count > 0:
        msg = f"[{table}] Duplicate primary key {keys}: {dup_count} duplicate row(s)"
        raise GrainMismatchError(msg)


def _format_zip_prefix(series: pd.Series[Any]) -> pd.Series[str]:
    if series.isna().any():
        raise ContractViolationError("Null value found in zip_code_prefix")
    return series.astype(int).astype(str).str.zfill(5)


def _parse_timestamps(
    df: pd.DataFrame,
    cols: tuple[str, ...],
    non_null_cols: tuple[str, ...],
    table: str,
) -> None:
    for col in cols:
        raw_non_null = int(df[col].notna().sum())
        parsed = pd.to_datetime(df[col], errors="coerce")
        parsed_non_null = int(parsed.notna().sum())
        if parsed_non_null < raw_non_null:
            bad = raw_non_null - parsed_non_null
            msg = f"[{table}] Failed to parse {bad} timestamp(s) in '{col}'"
            raise ContractViolationError(msg)
        if col in non_null_cols and parsed.isna().any():
            msg = f"[{table}] Null timestamp not allowed in required column '{col}'"
            raise ContractViolationError(msg)
        df[col] = parsed


def clean_geolocation(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate M:1 GPS pings to 1 median row per zip prefix within Brazil bounds."""
    _require_columns(
        raw_df,
        (
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_city",
            "geolocation_state",
        ),
        "geolocation",
    )
    df = raw_df.copy()
    df["geolocation_zip_code_prefix"] = _format_zip_prefix(df["geolocation_zip_code_prefix"])
    df["geolocation_lat"] = df["geolocation_lat"].astype("float64")
    df["geolocation_lng"] = df["geolocation_lng"].astype("float64")
    df["geolocation_city"] = df["geolocation_city"].astype(str).str.strip().str.lower()
    df["geolocation_state"] = df["geolocation_state"].astype(str).str.strip().str.upper()

    in_brazil = df["geolocation_lat"].between(BRAZIL_LAT_MIN, BRAZIL_LAT_MAX) & df[
        "geolocation_lng"
    ].between(BRAZIL_LNG_MIN, BRAZIL_LNG_MAX)
    df = df.loc[in_brazil].copy()

    dedup = (
        df.groupby("geolocation_zip_code_prefix", as_index=False, sort=True)
        .agg(
            geolocation_lat=("geolocation_lat", "median"),
            geolocation_lng=("geolocation_lng", "median"),
            geolocation_city=("geolocation_city", "first"),
            geolocation_state=("geolocation_state", "first"),
            ping_count=("geolocation_lat", "count"),
        )
        .reset_index(drop=True)
    )
    dedup["ping_count"] = dedup["ping_count"].astype("int64")
    _assert_unique_pk(dedup, ["geolocation_zip_code_prefix"], "geolocation")
    return dedup


def clean_category_translation(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean 1:1 Portuguese -> English category lookup and patch Olist's 2 missing categories."""
    _require_columns(
        raw_df,
        ("product_category_name", "product_category_name_english"),
        "category_translation",
    )
    df = raw_df[["product_category_name", "product_category_name_english"]].copy()
    df["product_category_name"] = df["product_category_name"].astype(str).str.strip().str.lower()
    df["product_category_name_english"] = (
        df["product_category_name_english"].astype(str).str.strip().str.lower()
    )

    existing = set(df["product_category_name"])
    extra_rows = [
        {"product_category_name": pt, "product_category_name_english": en}
        for pt, en in MISSING_CATEGORY_PATCHES.items()
        if pt not in existing
    ]
    if extra_rows:
        df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

    df = df.sort_values("product_category_name").reset_index(drop=True)
    _assert_unique_pk(df, ["product_category_name"], "category_translation")
    return df


def clean_customers(raw_df: pd.DataFrame, stg_geo: pd.DataFrame) -> pd.DataFrame:
    """Clean customers table and attach median zip coordinates via validated 1:1 left join."""
    _require_columns(
        raw_df,
        (
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ),
        "customers",
    )
    _assert_unique_pk(stg_geo, ["geolocation_zip_code_prefix"], "geolocation")

    df = raw_df.copy()
    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["customer_unique_id"] = df["customer_unique_id"].astype(str).str.strip()
    _assert_unique_pk(df, ["customer_id"], "customers")

    df["customer_zip_code_prefix"] = _format_zip_prefix(df["customer_zip_code_prefix"])
    df["customer_city"] = df["customer_city"].astype(str).str.strip().str.lower()
    df["customer_state"] = df["customer_state"].astype(str).str.strip().str.upper()

    geo_lookup = stg_geo[
        ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"]
    ].rename(
        columns={
            "geolocation_zip_code_prefix": "customer_zip_code_prefix",
            "geolocation_lat": "customer_lat",
            "geolocation_lng": "customer_lng",
        }
    )
    n_before = len(df)
    merged = df.merge(geo_lookup, on="customer_zip_code_prefix", how="left", validate="many_to_one")
    if len(merged) != n_before:
        msg = f"[customers] Row count changed after geo join: {n_before} -> {len(merged)}"
        raise GrainMismatchError(msg)
    return merged


def clean_sellers(raw_df: pd.DataFrame, stg_geo: pd.DataFrame) -> pd.DataFrame:
    """Clean sellers table and attach median zip coordinates via validated 1:1 left join."""
    _require_columns(
        raw_df,
        ("seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"),
        "sellers",
    )
    _assert_unique_pk(stg_geo, ["geolocation_zip_code_prefix"], "geolocation")

    df = raw_df.copy()
    df["seller_id"] = df["seller_id"].astype(str).str.strip()
    _assert_unique_pk(df, ["seller_id"], "sellers")

    df["seller_zip_code_prefix"] = _format_zip_prefix(df["seller_zip_code_prefix"])
    df["seller_city"] = df["seller_city"].astype(str).str.strip().str.lower()
    df["seller_state"] = df["seller_state"].astype(str).str.strip().str.upper()

    geo_lookup = stg_geo[
        ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"]
    ].rename(
        columns={
            "geolocation_zip_code_prefix": "seller_zip_code_prefix",
            "geolocation_lat": "seller_lat",
            "geolocation_lng": "seller_lng",
        }
    )
    n_before = len(df)
    merged = df.merge(geo_lookup, on="seller_zip_code_prefix", how="left", validate="many_to_one")
    if len(merged) != n_before:
        msg = f"[sellers] Row count changed after geo join: {n_before} -> {len(merged)}"
        raise GrainMismatchError(msg)
    return merged


def clean_products(raw_df: pd.DataFrame, stg_cat: pd.DataFrame) -> pd.DataFrame:
    """Fix column typos, map English categories (1:1), and compute product_volume_cm3."""
    _require_columns(
        raw_df,
        (
            "product_id",
            "product_category_name",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
        "products",
    )
    _assert_unique_pk(stg_cat, ["product_category_name"], "category_translation")

    df = raw_df.rename(
        columns={
            "product_name_lenght": "product_name_length",
            "product_description_lenght": "product_description_length",
        }
    ).copy()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    _assert_unique_pk(df, ["product_id"], "products")

    has_cat = df["product_category_name"].notna()
    df.loc[has_cat, "product_category_name"] = (
        df.loc[has_cat, "product_category_name"].astype(str).str.strip().str.lower()
    )

    numeric_cols = (
        "product_name_length",
        "product_description_length",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    )
    for col in numeric_cols:
        df[col] = df[col].astype("float64")
        if (df[col].dropna() < 0).any():
            msg = f"[products] Negative value found in '{col}'"
            raise ContractViolationError(msg)

    n_before = len(df)
    merged = df.merge(stg_cat, on="product_category_name", how="left", validate="many_to_one")
    if len(merged) != n_before:
        msg = f"[products] Row count changed after category join: {n_before} -> {len(merged)}"
        raise GrainMismatchError(msg)

    merged["product_category_name_english"] = merged["product_category_name_english"].fillna(
        "unknown"
    )
    merged["product_volume_cm3"] = (
        merged["product_length_cm"] * merged["product_height_cm"] * merged["product_width_cm"]
    )
    return merged


def clean_orders(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean master order spine (all statuses preserved!) and parse lifecycle timestamps."""
    ts_cols = (
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    )
    _require_columns(raw_df, ("order_id", "customer_id", "order_status", *ts_cols), "orders")

    df = raw_df.copy()
    df["order_id"] = df["order_id"].astype(str).str.strip()
    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["order_status"] = df["order_status"].astype(str).str.strip().str.lower()
    _assert_unique_pk(df, ["order_id"], "orders")
    if df["customer_id"].isna().any():
        raise ContractViolationError("[orders] Null customer_id found")

    _parse_timestamps(
        df,
        cols=ts_cols,
        non_null_cols=("order_purchase_timestamp", "order_estimated_delivery_date"),
        table="orders",
    )
    return df


def clean_order_items(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean order_items table, parse shipping_limit_date, and enforce composite PK & bounds."""
    _require_columns(
        raw_df,
        (
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ),
        "order_items",
    )
    df = raw_df.copy()
    df["order_id"] = df["order_id"].astype(str).str.strip()
    df["order_item_id"] = df["order_item_id"].astype("int64")
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["seller_id"] = df["seller_id"].astype(str).str.strip()
    _assert_unique_pk(df, ["order_id", "order_item_id"], "order_items")

    _parse_timestamps(
        df,
        cols=("shipping_limit_date",),
        non_null_cols=("shipping_limit_date",),
        table="order_items",
    )
    for col in ("price", "freight_value"):
        df[col] = df[col].astype("float64")
        if df[col].isna().any() or (df[col] < 0).any():
            msg = f"[order_items] Invalid or negative '{col}'"
            raise ContractViolationError(msg)
    return df


def clean_order_payments(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean order_payments table and enforce composite PK & non-negative payment bounds."""
    _require_columns(
        raw_df,
        (
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ),
        "order_payments",
    )
    df = raw_df.copy()
    df["order_id"] = df["order_id"].astype(str).str.strip()
    df["payment_sequential"] = df["payment_sequential"].astype("int64")
    df["payment_type"] = df["payment_type"].astype(str).str.strip().str.lower()
    df["payment_installments"] = df["payment_installments"].astype("int64")
    df["payment_value"] = df["payment_value"].astype("float64")
    _assert_unique_pk(df, ["order_id", "payment_sequential"], "order_payments")

    if (df["payment_installments"] < 0).any():
        raise ContractViolationError("[order_payments] Negative 'payment_installments'")
    if df["payment_value"].isna().any() or (df["payment_value"] < 0).any():
        raise ContractViolationError("[order_payments] Invalid or negative 'payment_value'")
    return df


def clean_order_reviews(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean order_reviews table, validate 1..5 score bounds, and normalize comment whitespace."""
    _require_columns(
        raw_df,
        (
            "review_id",
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ),
        "order_reviews",
    )
    df = raw_df.copy()
    df["review_id"] = df["review_id"].astype(str).str.strip()
    df["order_id"] = df["order_id"].astype(str).str.strip()
    _assert_unique_pk(df, ["review_id", "order_id"], "order_reviews")

    if df["review_score"].isna().any():
        raise ContractViolationError("[order_reviews] Null 'review_score'")
    df["review_score"] = df["review_score"].astype("int64")
    if not df["review_score"].isin([1, 2, 3, 4, 5]).all():
        raise ContractViolationError("[order_reviews] 'review_score' must be in {1, 2, 3, 4, 5}")

    for text_col in ("review_comment_title", "review_comment_message"):
        mask = df[text_col].notna()
        df.loc[mask, text_col] = (
            df.loc[mask, text_col]
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    _parse_timestamps(
        df,
        cols=("review_creation_date", "review_answer_timestamp"),
        non_null_cols=("review_creation_date", "review_answer_timestamp"),
        table="order_reviews",
    )
    return df


def run_raw_to_staging(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Run idempotent raw -> staging pipeline for all 9 Olist sources and write Parquet files."""
    verify_raw_data(raw_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    stg_geo = clean_geolocation(pd.read_csv(raw_dir / "olist_geolocation_dataset.csv"))
    stg_cat = clean_category_translation(
        pd.read_csv(raw_dir / "product_category_name_translation.csv")
    )
    stg_cust = clean_customers(pd.read_csv(raw_dir / "olist_customers_dataset.csv"), stg_geo)
    stg_sell = clean_sellers(pd.read_csv(raw_dir / "olist_sellers_dataset.csv"), stg_geo)
    stg_prod = clean_products(pd.read_csv(raw_dir / "olist_products_dataset.csv"), stg_cat)
    stg_ord = clean_orders(pd.read_csv(raw_dir / "olist_orders_dataset.csv"))
    stg_items = clean_order_items(pd.read_csv(raw_dir / "olist_order_items_dataset.csv"))
    stg_pay = clean_order_payments(pd.read_csv(raw_dir / "olist_order_payments_dataset.csv"))
    stg_rev = clean_order_reviews(pd.read_csv(raw_dir / "olist_order_reviews_dataset.csv"))

    tables: dict[str, pd.DataFrame] = {
        "geolocation": stg_geo,
        "category_translation": stg_cat,
        "customers": stg_cust,
        "sellers": stg_sell,
        "products": stg_prod,
        "orders": stg_ord,
        "order_items": stg_items,
        "order_payments": stg_pay,
        "order_reviews": stg_rev,
    }

    manifest: dict[str, int] = {}
    for name in STAGE_TABLE_NAMES:
        table_df = tables[name]
        table_df.to_parquet(staging_dir / f"{name}.parquet", index=False)
        manifest[name] = len(table_df)

    return manifest
