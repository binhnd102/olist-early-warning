"""Modular T0 and T1 event-time FeatureBuilders (Empirical Bayes spared)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.contracts.exceptions import GrainMismatchError
from src.contracts.protocols import FeatureBuilder, StagingTables

EARTH_RADIUS_KM: float = 6371.0088


def compute_haversine_km(
    lat1: pd.Series[float],
    lng1: pd.Series[float],
    lat2: pd.Series[float],
    lng2: pd.Series[float],
) -> pd.Series[float]:
    """Vectorized great-circle distance in kilometers (propagates NaN cleanly)."""
    lat1_rad = np.radians(lat1.to_numpy(dtype="float64"))
    lng1_rad = np.radians(lng1.to_numpy(dtype="float64"))
    lat2_rad = np.radians(lat2.to_numpy(dtype="float64"))
    lng2_rad = np.radians(lng2.to_numpy(dtype="float64"))

    dlat = lat2_rad - lat1_rad
    dlng = lng2_rad - lng1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlng / 2.0) ** 2
    c = 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
    return pd.Series(EARTH_RADIUS_KM * c, index=lat1.index, dtype="float64")


def extract_primary_item_per_order(order_items: pd.DataFrame) -> pd.DataFrame:
    """Pick 1 primary item row per order_id (highest price, tie-broken by lowest order_item_id)."""
    if order_items.empty:
        return pd.DataFrame(columns=["order_id", "product_id", "seller_id"])
    sorted_items = order_items.sort_values(
        by=["order_id", "price", "order_item_id"],
        ascending=[True, False, True],
    )
    primary = sorted_items.drop_duplicates(subset=["order_id"], keep="first")
    return primary[["order_id", "product_id", "seller_id"]].reset_index(drop=True)


class OrderTimingT0Builder:
    """T0 checkout & promised delivery window clues from `orders`."""

    @property
    def name(self) -> str:
        return "order_timing_t0"

    def build(self, spine: pd.DataFrame, tables: StagingTables) -> pd.DataFrame:
        ord_lookup = tables.orders[
            [
                "order_id",
                "order_purchase_timestamp",
                "order_approved_at",
                "order_estimated_delivery_date",
            ]
        ]
        merged = spine[["order_id"]].merge(ord_lookup, on="order_id", how="left", validate="1:1")
        purchase_ts = merged["order_purchase_timestamp"]
        approved_ts = merged["order_approved_at"]
        est_ts = merged["order_estimated_delivery_date"]

        approval_lag_hours = ((approved_ts - purchase_ts).dt.total_seconds() / 3600.0).clip(
            lower=0.0
        )
        promised_eta_days = ((est_ts - purchase_ts).dt.total_seconds() / 86400.0).clip(lower=0.0)

        return pd.DataFrame(
            {
                "order_id": merged["order_id"],
                "approval_lag_hours": approval_lag_hours.astype("float64"),
                "promised_eta_days": promised_eta_days.astype("float64"),
                "purchase_hour": purchase_ts.dt.hour.astype("int64"),
                "purchase_dayofweek": purchase_ts.dt.day_of_week.astype("int64"),
                "purchase_month": purchase_ts.dt.month.astype("int64"),
            }
        )


class CartProductPaymentT0Builder:
    """T0 order-grain rollups of basket size, SKU dimensions/photos, category, and payments."""

    @property
    def name(self) -> str:
        return "cart_product_payment_t0"

    def build(self, spine: pd.DataFrame, tables: StagingTables) -> pd.DataFrame:
        items_prod = tables.order_items.merge(
            tables.products[
                [
                    "product_id",
                    "product_category_name_english",
                    "product_weight_g",
                    "product_volume_cm3",
                    "product_photos_qty",
                    "product_description_length",
                ]
            ],
            on="product_id",
            how="left",
            validate="many_to_one",
        )
        if len(items_prod) != len(tables.order_items):
            msg = "[cart_product_payment_t0] Item-product join changed row count"
            raise GrainMismatchError(msg)

        if items_prod.empty:
            items_agg = pd.DataFrame(
                columns=[
                    "order_id",
                    "n_items",
                    "n_unique_products",
                    "n_sellers",
                    "total_price",
                    "total_freight",
                    "max_product_weight_g",
                    "total_product_weight_g",
                    "max_product_volume_cm3",
                    "min_product_photos_qty",
                    "min_description_length",
                ]
            )
            primary_cat = pd.DataFrame(columns=["order_id", "primary_category_en"])
        else:
            items_agg = items_prod.groupby("order_id", as_index=False).agg(
                n_items=("order_item_id", "count"),
                n_unique_products=("product_id", "nunique"),
                n_sellers=("seller_id", "nunique"),
                total_price=("price", "sum"),
                total_freight=("freight_value", "sum"),
                max_product_weight_g=("product_weight_g", "max"),
                total_product_weight_g=("product_weight_g", lambda s: s.sum(min_count=1)),
                max_product_volume_cm3=("product_volume_cm3", "max"),
                min_product_photos_qty=("product_photos_qty", "min"),
                min_description_length=("product_description_length", "min"),
            )
            primary_items = extract_primary_item_per_order(tables.order_items)
            primary_cat = primary_items[["order_id", "product_id"]].merge(
                tables.products[["product_id", "product_category_name_english"]],
                on="product_id",
                how="left",
                validate="many_to_one",
            )[["order_id", "product_category_name_english"]].rename(
                columns={"product_category_name_english": "primary_category_en"}
            )

        if tables.order_payments.empty:
            pay_agg = pd.DataFrame(
                columns=[
                    "order_id",
                    "payment_total_value",
                    "payment_max_installments",
                    "payment_n_methods",
                    "has_voucher_payment",
                    "primary_payment_type",
                ]
            )
        else:
            pay_df = tables.order_payments.copy()
            pay_df["_is_voucher"] = pay_df["payment_type"] == "voucher"
            pay_agg_base = pay_df.groupby("order_id", as_index=False).agg(
                payment_total_value=("payment_value", "sum"),
                payment_max_installments=("payment_installments", "max"),
                payment_n_methods=("payment_sequential", "count"),
                has_voucher_payment=("_is_voucher", "any"),
            )
            pay_primary = (
                pay_df.sort_values(
                    by=["order_id", "payment_value", "payment_sequential"],
                    ascending=[True, False, True],
                )
                .drop_duplicates(subset=["order_id"], keep="first")[["order_id", "payment_type"]]
                .rename(columns={"payment_type": "primary_payment_type"})
            )
            pay_agg = pay_agg_base.merge(pay_primary, on="order_id", how="left", validate="1:1")

        out = (
            spine[["order_id"]]
            .merge(items_agg, on="order_id", how="left", validate="1:1")
            .merge(primary_cat, on="order_id", how="left", validate="1:1")
            .merge(pay_agg, on="order_id", how="left", validate="1:1")
        )

        n_items = out["n_items"].fillna(0).astype("int64")
        n_unique_products = out["n_unique_products"].fillna(0).astype("int64")
        n_sellers = out["n_sellers"].fillna(0).astype("int64")
        has_items = n_items > 0
        is_multi_seller = n_sellers > 1

        total_price = out["total_price"].astype("float64")
        total_freight = out["total_freight"].astype("float64")
        safe_price = total_price.where(total_price > 0.0)
        freight_to_price_ratio = (total_freight / safe_price).astype("float64")

        return pd.DataFrame(
            {
                "order_id": out["order_id"],
                "has_items": has_items.astype(bool),
                "n_items": n_items,
                "n_unique_products": n_unique_products,
                "n_sellers": n_sellers,
                "is_multi_seller": is_multi_seller.astype(bool),
                "total_price": total_price,
                "total_freight": total_freight,
                "freight_to_price_ratio": freight_to_price_ratio,
                "max_product_weight_g": out["max_product_weight_g"].astype("float64"),
                "total_product_weight_g": out["total_product_weight_g"].astype("float64"),
                "max_product_volume_cm3": out["max_product_volume_cm3"].astype("float64"),
                "min_product_photos_qty": out["min_product_photos_qty"].astype("float64"),
                "min_description_length": out["min_description_length"].astype("float64"),
                "primary_category_en": out["primary_category_en"].fillna("unknown").astype(str),
                "payment_total_value": out["payment_total_value"].astype("float64"),
                "payment_max_installments": out["payment_max_installments"].astype("float64"),
                "payment_n_methods": out["payment_n_methods"].fillna(0).astype("int64"),
                "has_voucher_payment": out["has_voucher_payment"]
                .astype("boolean")
                .fillna(False)
                .astype(bool),
                "primary_payment_type": out["primary_payment_type"].fillna("unknown").astype(str),
            }
        )


class RouteLogisticsT0Builder:
    """T0 customer-seller geography, cross-state flag, and Haversine route distance."""

    @property
    def name(self) -> str:
        return "route_logistics_t0"

    def build(self, spine: pd.DataFrame, tables: StagingTables) -> pd.DataFrame:
        cust = tables.customers[
            [
                "customer_id",
                "customer_zip_code_prefix",
                "customer_state",
                "customer_lat",
                "customer_lng",
            ]
        ]
        sell = tables.sellers[
            [
                "seller_id",
                "seller_zip_code_prefix",
                "seller_state",
                "seller_lat",
                "seller_lng",
            ]
        ].rename(columns={"seller_id": "primary_seller_id"})

        merged = (
            spine[["order_id", "customer_id", "primary_seller_id"]]
            .merge(cust, on="customer_id", how="left", validate="many_to_one")
            .merge(sell, on="primary_seller_id", how="left", validate="many_to_one")
        )

        cust_state = merged["customer_state"].fillna("UNKNOWN").astype(str)
        has_seller = merged["seller_state"].notna()
        sell_state = merged["seller_state"].fillna("UNKNOWN").astype(str)

        is_cross_state = has_seller & (cust_state != sell_state)
        is_same_zip = has_seller & (
            merged["customer_zip_code_prefix"] == merged["seller_zip_code_prefix"]
        )
        haversine_km = compute_haversine_km(
            merged["seller_lat"].astype("float64"),
            merged["seller_lng"].astype("float64"),
            merged["customer_lat"].astype("float64"),
            merged["customer_lng"].astype("float64"),
        )

        return pd.DataFrame(
            {
                "order_id": merged["order_id"],
                "customer_state": cust_state,
                "primary_seller_state": sell_state,
                "is_cross_state": is_cross_state.astype(bool),
                "is_same_zip_prefix": is_same_zip.astype(bool),
                "haversine_km": haversine_km,
            }
        )


class CarrierHandoffT1Builder:
    """T1 carrier handoff SLA clues strictly observable at carrier drop or SLA expiry."""

    @property
    def name(self) -> str:
        return "carrier_handoff_t1"

    def build(self, spine: pd.DataFrame, tables: StagingTables) -> pd.DataFrame:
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
            spine[["order_id", "t1_cutoff_timestamp"]]
            .merge(ord_cols, on="order_id", how="left", validate="1:1")
            .merge(ship_limits, on="order_id", how="left", validate="1:1")
        )

        carrier_ts = merged["order_delivered_carrier_date"]
        limit_ts = merged["min_shipping_limit"]
        purchase_ts = merged["order_purchase_timestamp"]
        est_ts = merged["order_estimated_delivery_date"]
        t1_ts = merged["t1_cutoff_timestamp"]

        is_missing_handoff = carrier_ts.isna()
        handoff_delay_days = (carrier_ts - limit_ts).dt.total_seconds() / 86400.0
        dispatch_lag_days = (carrier_ts - purchase_ts).dt.total_seconds() / 86400.0
        is_late_handoff = (handoff_delay_days > 0.0).fillna(False) | is_missing_handoff
        remaining_eta_days = (est_ts - t1_ts).dt.total_seconds() / 86400.0

        return pd.DataFrame(
            {
                "order_id": merged["order_id"],
                "is_missing_carrier_handoff": is_missing_handoff.astype(bool),
                "seller_handoff_delay_days": handoff_delay_days.astype("float64"),
                "carrier_dispatch_lag_days": dispatch_lag_days.astype("float64"),
                "is_late_handoff": is_late_handoff.astype(bool),
                "remaining_eta_days": remaining_eta_days.astype("float64"),
            }
        )


DEFAULT_EVENT_BUILDERS: tuple[FeatureBuilder, ...] = (
    OrderTimingT0Builder(),
    CartProductPaymentT0Builder(),
    RouteLogisticsT0Builder(),
    CarrierHandoffT1Builder(),
)
