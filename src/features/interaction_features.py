"""Modular FeatureBuilder for error-driven P1/P2 logistics & corridor interaction features."""

from __future__ import annotations

import pandas as pd

from src.contracts.protocols import StagingTables
from src.features.event_features import compute_haversine_km


class LogisticsInteractionBuilder:
    """Computes P2 route corridor (T0) and P1 carrier transit-speed / ETA-slack ratios (T1)."""

    @property
    def name(self) -> str:
        return "logistics_interactions_v2"

    def build(self, spine: pd.DataFrame, tables: StagingTables) -> pd.DataFrame:
        cust = tables.customers[["customer_id", "customer_state", "customer_lat", "customer_lng"]]
        sell = tables.sellers[["seller_id", "seller_state", "seller_lat", "seller_lng"]].rename(
            columns={"seller_id": "primary_seller_id"}
        )
        ord_cols = tables.orders[
            [
                "order_id",
                "order_purchase_timestamp",
                "order_delivered_carrier_date",
                "order_estimated_delivery_date",
            ]
        ]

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

        merged = (
            spine[["order_id", "customer_id", "primary_seller_id", "t1_cutoff_timestamp"]]
            .merge(cust, on="customer_id", how="left", validate="many_to_one")
            .merge(sell, on="primary_seller_id", how="left", validate="many_to_one")
            .merge(ord_cols, on="order_id", how="left", validate="1:1")
            .merge(ship_limits, on="order_id", how="left", validate="1:1")
        )

        cust_state = merged["customer_state"].fillna("UNKNOWN").astype(str)
        sell_state = merged["seller_state"].fillna("UNKNOWN").astype(str)
        route_pair = sell_state + "->" + cust_state

        km = compute_haversine_km(
            merged["seller_lat"].astype("float64"),
            merged["seller_lng"].astype("float64"),
            merged["customer_lat"].astype("float64"),
            merged["customer_lng"].astype("float64"),
        )

        purchase_ts = merged["order_purchase_timestamp"]
        carrier_ts = merged["order_delivered_carrier_date"]
        est_ts = merged["order_estimated_delivery_date"]
        limit_ts = merged["min_shipping_limit"]
        t1_ts = merged["t1_cutoff_timestamp"]

        promised_eta_days = ((est_ts - purchase_ts).dt.total_seconds() / 86400.0).clip(lower=1.0)
        remaining_eta_days = ((est_ts - t1_ts).dt.total_seconds() / 86400.0).clip(lower=1.0)
        dispatch_lag_days = (carrier_ts - purchase_ts).dt.total_seconds() / 86400.0
        handoff_delay_days = (carrier_ts - limit_ts).dt.total_seconds() / 86400.0

        return pd.DataFrame(
            {
                "order_id": merged["order_id"],
                "route_state_pair": route_pair.astype(str),
                "km_per_promised_day": (km / promised_eta_days).astype("float64"),
                "km_per_remaining_day": (km / remaining_eta_days).astype("float64"),
                "dispatch_pct_of_eta": (dispatch_lag_days / promised_eta_days).astype("float64"),
                "handoff_delay_pos_days": handoff_delay_days.clip(lower=0.0).astype("float64"),
            }
        )
