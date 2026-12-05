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

# Phase-2 error-driven features (P1 transit/ETA ratios + P2 route corridor, P4 drop purchase_month)
T0_V2_DELTA: tuple[str, ...] = (
    "route_state_pair",
    "km_per_promised_day",
)
T1_V2_DELTA: tuple[str, ...] = (
    "km_per_remaining_day",
    "dispatch_pct_of_eta",
    "handoff_delay_pos_days",
)

T0_V2_FEATURES: tuple[str, ...] = (
    *(f for f in T0_BASE_FEATURES if f != "purchase_month"),
    *T0_V2_DELTA,
)
T1_V2_FEATURES: tuple[str, ...] = (
    *T0_V2_FEATURES,
    *T1_DELTA_FEATURES,
    *T1_V2_DELTA,
)
T1_V2_WITH_MONTH_FEATURES: tuple[str, ...] = (
    *T1_BASE_FEATURES,
    *T0_V2_DELTA,
    *T1_V2_DELTA,
)

# Pruned sets: drop 8 zero/subsumed features (<0.3% gain in exp03) for simpler serving & SHAP
PRUNED_OUT_FEATURES: frozenset[str] = frozenset(
    {
        "is_late_handoff",
        "is_same_zip_prefix",
        "has_voucher_payment",
        "is_cross_state",
        "payment_n_methods",
        "primary_payment_type",
        "payment_max_installments",
        "purchase_dayofweek",
    }
)
T0_PRUNED_FEATURES: tuple[str, ...] = tuple(
    f for f in T0_V2_FEATURES if f not in PRUNED_OUT_FEATURES
)
T1_PRUNED_FEATURES: tuple[str, ...] = tuple(
    f for f in T1_V2_FEATURES if f not in PRUNED_OUT_FEATURES
)

LIVE_SPIKE_FEATURES: tuple[str, ...] = (
    "seller_orders_prev_24h",
    "seller_orders_prev_7d",
    "seller_open_orders_at_t0",
)
T0_PRUNED_SPIKE_FEATURES: tuple[str, ...] = (*T0_PRUNED_FEATURES, *LIVE_SPIKE_FEATURES)
T1_PRUNED_SPIKE_FEATURES: tuple[str, ...] = (*T1_PRUNED_FEATURES, *LIVE_SPIKE_FEATURES)

# Round-2 light prune: drop 4 redundant columns (<0.35% gain in exp06) -> 28 base + 5 carrier = 33
ROUND2_PRUNED_OUT: frozenset[str] = frozenset(
    {
        "primary_seller_state",
        "is_multi_seller",
        "purchase_hour",
        "total_product_weight_g",
    }
)
T1_ROUND2_PRUNED_BASE: tuple[str, ...] = tuple(
    f for f in T1_PRUNED_SPIKE_FEATURES if f not in ROUND2_PRUNED_OUT
)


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
