"""Modular staging -> mart assembly enforcing exact 1-row-per-order grain and glossary contracts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.contracts.exceptions import ContractViolationError, GrainMismatchError
from src.contracts.feature_glossary import (
    FEATURE_GLOSSARY,
    Checkpoint,
    select_features,
    validate_mart_schema,
)
from src.contracts.protocols import FeatureBuilder, StagingTables
from src.data.raw_to_staging import STAGE_TABLE_NAMES
from src.features.event_features import DEFAULT_EVENT_BUILDERS, extract_primary_item_per_order
from src.features.interaction_features import LogisticsInteractionBuilder
from src.features.workload_features import LiveWorkloadSpikeBuilder

DEFAULT_MART_BUILDERS: tuple[FeatureBuilder, ...] = (
    *DEFAULT_EVENT_BUILDERS,
    LogisticsInteractionBuilder(),
    LiveWorkloadSpikeBuilder(),
)


def load_staging_tables(staging_dir: Path) -> StagingTables:
    """Load all 9 validated staging Parquet tables into memory."""
    missing = [
        f"{name}.parquet"
        for name in STAGE_TABLE_NAMES
        if not (staging_dir / f"{name}.parquet").is_file()
    ]
    if missing:
        msg = f"Missing staging Parquet file(s) in {staging_dir}: {', '.join(missing)}"
        raise FileNotFoundError(msg)

    return StagingTables(
        geolocation=pd.read_parquet(staging_dir / "geolocation.parquet"),
        category_translation=pd.read_parquet(staging_dir / "category_translation.parquet"),
        customers=pd.read_parquet(staging_dir / "customers.parquet"),
        sellers=pd.read_parquet(staging_dir / "sellers.parquet"),
        products=pd.read_parquet(staging_dir / "products.parquet"),
        orders=pd.read_parquet(staging_dir / "orders.parquet"),
        order_items=pd.read_parquet(staging_dir / "order_items.parquet"),
        order_payments=pd.read_parquet(staging_dir / "order_payments.parquet"),
        order_reviews=pd.read_parquet(staging_dir / "order_reviews.parquet"),
    )


def build_order_spine(tables: StagingTables) -> pd.DataFrame:
    """Construct chronological 1-row-per-order spine with T0/T1 anchor timestamps."""
    orders = tables.orders
    dup_count = int(orders["order_id"].duplicated().sum())
    if dup_count > 0:
        msg = f"[spine] Duplicate order_id in orders staging table: {dup_count}"
        raise GrainMismatchError(msg)

    primary_items = extract_primary_item_per_order(tables.order_items)[
        ["order_id", "seller_id"]
    ].rename(columns={"seller_id": "primary_seller_id"})

    if tables.order_items.empty:
        ship_limits = pd.DataFrame(
            {
                "order_id": pd.Series(dtype=str),
                "min_shipping_limit": pd.Series(dtype="datetime64[ns]"),
            }
        )
    else:
        ship_limits = tables.order_items.groupby("order_id", as_index=False).agg(
            min_shipping_limit=("shipping_limit_date", "min")
        )

    spine = (
        orders[
            [
                "order_id",
                "customer_id",
                "order_purchase_timestamp",
                "order_approved_at",
                "order_delivered_carrier_date",
                "order_estimated_delivery_date",
            ]
        ]
        .merge(primary_items, on="order_id", how="left", validate="1:1")
        .merge(ship_limits, on="order_id", how="left", validate="1:1")
    )
    if len(spine) != len(orders):
        msg = f"[spine] Row count changed during spine assembly: {len(orders)} -> {len(spine)}"
        raise GrainMismatchError(msg)

    # T1 occurs at carrier handoff, or falls back to shipping_limit_date (or ETA) if never shipped
    t1_cutoff = (
        spine["order_delivered_carrier_date"]
        .fillna(spine["min_shipping_limit"])
        .fillna(spine["order_estimated_delivery_date"])
    )
    spine["t1_cutoff_timestamp"] = t1_cutoff

    spine = (
        spine[
            [
                "order_id",
                "customer_id",
                "primary_seller_id",
                "order_purchase_timestamp",
                "order_approved_at",
                "t1_cutoff_timestamp",
            ]
        ]
        .sort_values(by=["order_purchase_timestamp", "order_id"], ascending=[True, True])
        .reset_index(drop=True)
    )
    return spine


def build_targets(spine: pd.DataFrame, tables: StagingTables) -> pd.DataFrame:
    """Build T2_FORBIDDEN target labels (`y_angry`, `y_late`) while stripping review text."""
    if tables.order_reviews.empty:
        rev_agg = pd.DataFrame(
            {
                "order_id": pd.Series(dtype=str),
                "min_review_score": pd.Series(dtype="float64"),
            }
        )
    else:
        rev_agg = tables.order_reviews.groupby("order_id", as_index=False).agg(
            min_review_score=("review_score", "min")
        )
        rev_agg["min_review_score"] = rev_agg["min_review_score"].astype("float64")

    ord_outcomes = tables.orders[
        [
            "order_id",
            "order_status",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
    ]
    merged = (
        spine[["order_id"]]
        .merge(ord_outcomes, on="order_id", how="left", validate="1:1")
        .merge(rev_agg, on="order_id", how="left", validate="1:1")
    )

    terminal_fail = merged["order_status"].isin(["canceled", "unavailable"])
    is_undelivered = merged["order_delivered_customer_date"].isna() | terminal_fail
    low_review = (merged["min_review_score"] <= 2.0).fillna(False)
    delivered_late = (
        merged["order_delivered_customer_date"] > merged["order_estimated_delivery_date"]
    ).fillna(False)

    y_angry = (low_review | terminal_fail).astype("int64")
    y_late = (delivered_late | is_undelivered).astype("int64")

    return pd.DataFrame(
        {
            "order_id": merged["order_id"],
            "min_review_score": merged["min_review_score"].astype("float64"),
            "is_undelivered": is_undelivered.astype(bool),
            "y_angry": y_angry,
            "y_late": y_late,
        }
    )


def build_mart_from_staging_tables(
    tables: StagingTables,
    builders: tuple[FeatureBuilder, ...] = DEFAULT_MART_BUILDERS,
) -> pd.DataFrame:
    """Assemble order-grain mart by executing modular FeatureBuilders and contract checks."""
    spine = build_order_spine(tables)
    expected_rows = len(tables.orders)
    mart = spine.copy()

    for builder in builders:
        feat_df = builder.build(spine=spine, tables=tables)
        if "order_id" not in feat_df.columns:
            msg = f"[{builder.name}] FeatureBuilder output must contain 'order_id'"
            raise ContractViolationError(msg)
        dup_count = int(feat_df["order_id"].duplicated().sum())
        if dup_count > 0 or len(feat_df) != expected_rows:
            msg = (
                f"[{builder.name}] Violated 1-row-per-order grain "
                f"(rows={len(feat_df)}, expected={expected_rows}, dups={dup_count})"
            )
            raise GrainMismatchError(msg)

        new_cols = [col for col in feat_df.columns if col != "order_id"]
        overlap = set(new_cols) & set(mart.columns)
        if overlap:
            msg = f"[{builder.name}] Duplicate feature column(s): {', '.join(sorted(overlap))}"
            raise ContractViolationError(msg)

        mart = mart.merge(feat_df, on="order_id", how="left", validate="1:1")

    targets = build_targets(spine=spine, tables=tables)
    mart = mart.merge(targets, on="order_id", how="left", validate="1:1")

    if builders == DEFAULT_MART_BUILDERS:
        ordered_cols = [col for col in FEATURE_GLOSSARY if col in mart.columns]
        mart = mart[ordered_cols]
        validate_mart_schema(mart, expected_rows=expected_rows)
        # Verify both T0 and T1 feature slices pass strict contract gates
        select_features(mart, max_checkpoint=Checkpoint.T0)
        select_features(mart, max_checkpoint=Checkpoint.T1)

    return mart


def run_staging_to_mart(
    staging_dir: Path,
    mart_path: Path,
    builders: tuple[FeatureBuilder, ...] = DEFAULT_MART_BUILDERS,
) -> pd.DataFrame:
    """Load staging Parquet files, assemble & contract-check mart, and persist to Parquet."""
    tables = load_staging_tables(staging_dir)
    mart = build_mart_from_staging_tables(tables=tables, builders=builders)
    mart_path.parent.mkdir(parents=True, exist_ok=True)
    mart.to_parquet(mart_path, index=False)
    return mart
