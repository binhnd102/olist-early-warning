"""TDD tests proving RealtimeCarrierCongestionBuilder has zero future leakage (< t1)."""

from __future__ import annotations

import pandas as pd

from src.features.carrier_congestion import (
    REALTIME_CARRIER_COLS,
    compute_realtime_carrier_features,
)


def test_realtime_carrier_features_ignore_future_deliveries() -> None:
    """Wiping all delivery outcomes at or after t_query must leave features at t_query identical."""
    mart = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "primary_seller_id": ["s1", "s1", "s1"],
            "customer_state": ["RJ", "RJ", "RJ"],
            "route_state_pair": ["SP->RJ", "SP->RJ", "SP->RJ"],
            "t1_cutoff_timestamp": pd.to_datetime(
                ["2018-02-01 10:00:00", "2018-03-01 10:00:00", "2018-03-10 10:00:00"]
            ),
            "remaining_eta_days": [15.0, 15.0, 15.0],
            "handoff_delay_pos_days": [2.0, 0.0, 5.0],
            "y_late": [1, 1, 1],
        }
    )
    orders_full = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "order_delivered_carrier_date": pd.to_datetime(
                ["2018-02-01 10:00:00", "2018-03-01 10:00:00", "2018-03-10 10:00:00"]
            ),
            # o1 delivered Feb 20 (BEFORE o2's Mar 01 t1); o2 & o3 delivered AFTER Mar 01!
            "order_delivered_customer_date": pd.to_datetime(
                ["2018-02-20 10:00:00", "2018-03-20 10:00:00", "2018-04-01 10:00:00"]
            ),
            "order_estimated_delivery_date": pd.to_datetime(
                ["2018-02-16 10:00:00", "2018-03-16 10:00:00", "2018-03-25 10:00:00"]
            ),
        }
    )

    # Wipe out all deliveries occurring >= Mar 01 (o2 & o3)
    orders_wiped = orders_full.copy()
    mask_future = orders_wiped["order_id"].isin(["o2", "o3"])
    orders_wiped.loc[mask_future, "order_delivered_customer_date"] = pd.NaT

    f_full = compute_realtime_carrier_features(mart, orders_full, 0.10, 10.0, 0.10)
    f_wiped = compute_realtime_carrier_features(mart, orders_wiped, 0.10, 10.0, 0.10)

    # For order o2 (at Mar 01), wiping o2 & o3's future deliveries must not change a single bit!
    row_full = f_full.loc[f_full["order_id"] == "o2", list(REALTIME_CARRIER_COLS)].reset_index(
        drop=True
    )
    row_wiped = f_wiped.loc[f_wiped["order_id"] == "o2", list(REALTIME_CARRIER_COLS)].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(row_full, row_wiped)
