"""Code-enforced Feature Glossary governing checkpoints, policies, dtypes, and bounds."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import pandas as pd

from src.contracts.exceptions import (
    ContractViolationError,
    GrainMismatchError,
    LeakageViolationError,
)


class Checkpoint(StrEnum):
    """Operational milestone when a column becomes observable."""

    METADATA = "metadata"
    T0 = "t0_approved"
    T1 = "t1_carrier_handoff"
    T2_FORBIDDEN = "t2_post_outcome"


class FeaturePolicy(StrEnum):
    """Serving & leakage policy governing how a column is computed."""

    IDENTIFIER = "identifier"
    EVENT_TIME = "event_time"
    LIVE_SPIKE = "live_spike"
    EMPIRICAL_BAYES = "empirical_bayes"
    TARGET_ONLY = "target_only"


DTypeGroup = Literal["float64", "int64", "bool", "string", "datetime64"]


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Typed specification for a single column in `mart_orders.parquet`."""

    name: str
    checkpoint: Checkpoint
    policy: FeaturePolicy
    dtype: DTypeGroup
    nullable: bool
    min_val: float | None = None
    max_val: float | None = None
    description: str = ""


FORBIDDEN_RAW_T2_COLUMNS: frozenset[str] = frozenset(
    {
        "order_delivered_customer_date",
        "order_status",
        "review_id",
        "review_score",
        "review_comment_title",
        "review_comment_message",
        "review_creation_date",
        "review_answer_timestamp",
    }
)

_SPECS: tuple[FeatureSpec, ...] = (
    # --- Identifiers & Lifecycle Timestamps (METADATA) ---
    FeatureSpec("order_id", Checkpoint.METADATA, FeaturePolicy.IDENTIFIER, "string", False),
    FeatureSpec("customer_id", Checkpoint.METADATA, FeaturePolicy.IDENTIFIER, "string", False),
    FeatureSpec("primary_seller_id", Checkpoint.METADATA, FeaturePolicy.IDENTIFIER, "string", True),
    FeatureSpec(
        "order_purchase_timestamp",
        Checkpoint.METADATA,
        FeaturePolicy.IDENTIFIER,
        "datetime64",
        False,
    ),
    FeatureSpec(
        "order_approved_at",
        Checkpoint.METADATA,
        FeaturePolicy.IDENTIFIER,
        "datetime64",
        True,
    ),
    FeatureSpec(
        "t1_cutoff_timestamp",
        Checkpoint.METADATA,
        FeaturePolicy.IDENTIFIER,
        "datetime64",
        False,
    ),
    # --- T0: Order & Checkout Timing ---
    FeatureSpec(
        "approval_lag_hours",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "promised_eta_days",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        False,
        min_val=0.0,
    ),
    FeatureSpec(
        "purchase_hour",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "int64",
        False,
        min_val=0.0,
        max_val=23.0,
    ),
    FeatureSpec(
        "purchase_dayofweek",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "int64",
        False,
        min_val=0.0,
        max_val=6.0,
    ),
    FeatureSpec(
        "purchase_month",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "int64",
        False,
        min_val=1.0,
        max_val=12.0,
    ),
    # --- T0: Cart, SKU & Payment Clues ---
    FeatureSpec("has_items", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "bool", False),
    FeatureSpec(
        "n_items",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "int64",
        False,
        min_val=0.0,
    ),
    FeatureSpec(
        "n_unique_products",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "int64",
        False,
        min_val=0.0,
    ),
    FeatureSpec(
        "n_sellers",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "int64",
        False,
        min_val=0.0,
    ),
    FeatureSpec("is_multi_seller", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "bool", False),
    FeatureSpec(
        "total_price",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "total_freight",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "freight_to_price_ratio",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "max_product_weight_g",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "total_product_weight_g",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "max_product_volume_cm3",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "min_product_photos_qty",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "min_description_length",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec("primary_category_en", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "string", False),
    FeatureSpec(
        "payment_total_value",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "payment_max_installments",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "payment_n_methods",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "int64",
        False,
        min_val=0.0,
    ),
    FeatureSpec("has_voucher_payment", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "bool", False),
    FeatureSpec("primary_payment_type", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "string", False),
    # --- T0: Logistics & Route Geography ---
    FeatureSpec("customer_state", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "string", False),
    FeatureSpec("primary_seller_state", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "string", False),
    FeatureSpec("is_cross_state", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "bool", False),
    FeatureSpec("is_same_zip_prefix", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "bool", False),
    FeatureSpec(
        "haversine_km",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
        max_val=10000.0,
    ),
    FeatureSpec("route_state_pair", Checkpoint.T0, FeaturePolicy.EVENT_TIME, "string", False),
    FeatureSpec(
        "km_per_promised_day",
        Checkpoint.T0,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    # --- T0: Live Seller Workload Spikes (strictly < t) ---
    FeatureSpec(
        "seller_orders_prev_24h",
        Checkpoint.T0,
        FeaturePolicy.LIVE_SPIKE,
        "int64",
        False,
        min_val=0.0,
    ),
    FeatureSpec(
        "seller_orders_prev_7d",
        Checkpoint.T0,
        FeaturePolicy.LIVE_SPIKE,
        "int64",
        False,
        min_val=0.0,
    ),
    FeatureSpec(
        "seller_open_orders_at_t0",
        Checkpoint.T0,
        FeaturePolicy.LIVE_SPIKE,
        "int64",
        False,
        min_val=0.0,
    ),
    # --- T1: Carrier Handoff & Dispatch SLA ---
    FeatureSpec(
        "is_missing_carrier_handoff",
        Checkpoint.T1,
        FeaturePolicy.EVENT_TIME,
        "bool",
        False,
    ),
    FeatureSpec(
        "seller_handoff_delay_days",
        Checkpoint.T1,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
    ),
    FeatureSpec(
        "carrier_dispatch_lag_days",
        Checkpoint.T1,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
    ),
    FeatureSpec("is_late_handoff", Checkpoint.T1, FeaturePolicy.EVENT_TIME, "bool", False),
    FeatureSpec(
        "remaining_eta_days",
        Checkpoint.T1,
        FeaturePolicy.EVENT_TIME,
        "float64",
        False,
    ),
    FeatureSpec(
        "km_per_remaining_day",
        Checkpoint.T1,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    FeatureSpec(
        "dispatch_pct_of_eta",
        Checkpoint.T1,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
    ),
    FeatureSpec(
        "handoff_delay_pos_days",
        Checkpoint.T1,
        FeaturePolicy.EVENT_TIME,
        "float64",
        True,
        min_val=0.0,
    ),
    # --- T2_FORBIDDEN: Targets & Post-Outcome Labels ONLY ---
    FeatureSpec(
        "min_review_score",
        Checkpoint.T2_FORBIDDEN,
        FeaturePolicy.TARGET_ONLY,
        "float64",
        True,
        min_val=1.0,
        max_val=5.0,
    ),
    FeatureSpec(
        "is_undelivered",
        Checkpoint.T2_FORBIDDEN,
        FeaturePolicy.TARGET_ONLY,
        "bool",
        False,
    ),
    FeatureSpec(
        "y_angry",
        Checkpoint.T2_FORBIDDEN,
        FeaturePolicy.TARGET_ONLY,
        "int64",
        False,
        min_val=0.0,
        max_val=1.0,
    ),
    FeatureSpec(
        "y_late",
        Checkpoint.T2_FORBIDDEN,
        FeaturePolicy.TARGET_ONLY,
        "int64",
        False,
        min_val=0.0,
        max_val=1.0,
    ),
)

FEATURE_GLOSSARY: dict[str, FeatureSpec] = {spec.name: spec for spec in _SPECS}


def _allowed_checkpoints_for_model(max_checkpoint: Checkpoint) -> frozenset[Checkpoint]:
    if max_checkpoint == Checkpoint.T0:
        return frozenset({Checkpoint.T0})
    if max_checkpoint == Checkpoint.T1:
        return frozenset({Checkpoint.T0, Checkpoint.T1})
    msg = f"Cannot use checkpoint '{max_checkpoint}' for feature matrix construction"
    raise LeakageViolationError(msg)


def _validate_column_values(series: pd.Series[Any], spec: FeatureSpec) -> None:
    if not spec.nullable and series.isna().any():
        n_null = int(series.isna().sum())
        msg = f"Non-nullable column '{spec.name}' contains {n_null} null value(s)"
        raise ContractViolationError(msg)

    if spec.min_val is not None or spec.max_val is not None:
        non_null = pd.to_numeric(series.dropna(), errors="raise")
        if spec.min_val is not None and (non_null < spec.min_val).any():
            msg = f"Column '{spec.name}' violates min_val={spec.min_val}"
            raise ContractViolationError(msg)
        if spec.max_val is not None and (non_null > spec.max_val).any():
            msg = f"Column '{spec.name}' violates max_val={spec.max_val}"
            raise ContractViolationError(msg)


def enforce_contract(df: pd.DataFrame, max_checkpoint: Checkpoint) -> pd.DataFrame:
    """Fail-loud gate for feature matrices: blocks T2/future leaks, unknowns, and bounds."""
    allowed_cps = _allowed_checkpoints_for_model(max_checkpoint)

    for col in df.columns:
        if col in FORBIDDEN_RAW_T2_COLUMNS:
            msg = f"Forbidden raw T2 post-outcome column '{col}' detected in feature matrix"
            raise LeakageViolationError(msg)
        if col not in FEATURE_GLOSSARY:
            msg = f"Found unregistered column '{col}' not declared in FEATURE_GLOSSARY"
            raise ContractViolationError(msg)

        spec = FEATURE_GLOSSARY[col]
        if spec.checkpoint == Checkpoint.T2_FORBIDDEN or spec.policy == FeaturePolicy.TARGET_ONLY:
            msg = f"Target / post-outcome column '{col}' cannot enter X at {max_checkpoint}"
            raise LeakageViolationError(msg)
        if spec.checkpoint == Checkpoint.METADATA or spec.policy == FeaturePolicy.IDENTIFIER:
            msg = f"Identifier/metadata column '{col}' cannot enter X at {max_checkpoint}"
            raise ContractViolationError(msg)
        if spec.checkpoint not in allowed_cps:
            msg = (
                f"Future checkpoint leak: column '{col}' ({spec.checkpoint}) "
                f"is not observable at {max_checkpoint}"
            )
            raise LeakageViolationError(msg)

        _validate_column_values(df[col], spec)

    return df.copy()


def select_features(mart_df: pd.DataFrame, max_checkpoint: Checkpoint) -> pd.DataFrame:
    """Slice registered model features up to `max_checkpoint` from a mart DataFrame and validate."""
    allowed_cps = _allowed_checkpoints_for_model(max_checkpoint)
    selected_cols = [
        col
        for col in mart_df.columns
        if col in FEATURE_GLOSSARY and FEATURE_GLOSSARY[col].checkpoint in allowed_cps
    ]
    return enforce_contract(mart_df[selected_cols], max_checkpoint=max_checkpoint)


def validate_mart_schema(df: pd.DataFrame, expected_rows: int | None = None) -> None:
    """Validate full `mart_orders.parquet` grain, registered glossary coverage, and value bounds."""
    if "order_id" not in df.columns:
        raise ContractViolationError("Mart DataFrame is missing primary key 'order_id'")
    if df["order_id"].isna().any():
        raise ContractViolationError("Mart DataFrame has null 'order_id'")
    dup_count = int(df["order_id"].duplicated().sum())
    if dup_count > 0:
        msg = f"Mart violates 1-row-per-order grain: {dup_count} duplicate order_id(s)"
        raise GrainMismatchError(msg)
    if expected_rows is not None and len(df) != expected_rows:
        msg = f"Mart row count {len(df)} != expected {expected_rows}"
        raise GrainMismatchError(msg)

    for col in df.columns:
        if col in FORBIDDEN_RAW_T2_COLUMNS:
            msg = f"Forbidden raw T2 column '{col}' must not be persisted in mart_orders"
            raise LeakageViolationError(msg)
        if col not in FEATURE_GLOSSARY:
            msg = f"Unregistered column '{col}' in mart_orders"
            raise ContractViolationError(msg)

    missing_registered = [name for name in FEATURE_GLOSSARY if name not in df.columns]
    if missing_registered:
        msg = f"Missing registered mart column(s): {', '.join(missing_registered)}"
        raise ContractViolationError(msg)

    for name, spec in FEATURE_GLOSSARY.items():
        _validate_column_values(df[name], spec)
