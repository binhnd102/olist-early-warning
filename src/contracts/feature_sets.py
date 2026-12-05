"""Explicit, frozen feature allowlists paired with runtime contract enforcement."""

from __future__ import annotations

import pandas as pd

from src.contracts.exceptions import ContractViolationError
from src.contracts.feature_glossary import Checkpoint, enforce_contract

T0_BASE_FEATURES: tuple[str, ...] = (
    # Timing & promised window
    "approval_lag_hours",
    "promised_eta_days",
    "purchase_hour",
    "purchase_dayofweek",
    "purchase_month",
    # Cart & SKU
    "n_items",
    "n_unique_products",
    "n_sellers",
    "is_multi_seller",
    "total_price",
    "total_freight",
    "freight_to_price_ratio",
    "max_product_weight_g",
    "total_product_weight_g",
    "max_product_volume_cm3",
    "min_product_photos_qty",
    "min_description_length",
    "primary_category_en",
    # Payment
    "payment_total_value",
    "payment_max_installments",
    "payment_n_methods",
    "has_voucher_payment",
    "primary_payment_type",
    # Geography & route
    "customer_state",
    "primary_seller_state",
    "is_cross_state",
    "is_same_zip_prefix",
    "haversine_km",
)

T1_DELTA_FEATURES: tuple[str, ...] = (
    "is_missing_carrier_handoff",
    "seller_handoff_delay_days",
    "carrier_dispatch_lag_days",
    "is_late_handoff",
    "remaining_eta_days",
)

T1_BASE_FEATURES: tuple[str, ...] = (*T0_BASE_FEATURES, *T1_DELTA_FEATURES)


def extract_feature_set(
    df: pd.DataFrame,
    features: tuple[str, ...],
    max_checkpoint: Checkpoint,
) -> pd.DataFrame:
    """Slice an explicit feature tuple from `df` and enforce checkpoint/schema contracts."""
    missing = [col for col in features if col not in df.columns]
    if missing:
        msg = f"Missing requested feature(s) in DataFrame: {', '.join(missing)}"
        raise ContractViolationError(msg)
    return enforce_contract(df[list(features)], max_checkpoint=max_checkpoint)
