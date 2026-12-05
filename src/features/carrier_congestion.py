"""Strictly `< t` 30-day rolling real-time carrier, corridor, and depot congestion signals.

Every feature at query timestamp `t1_cutoff_timestamp` uses ONLY:
  - Prior orders whose `order_delivered_customer_date < t1` (30-day rolling window)
  - Prior orders whose `order_estimated_delivery_date < t1` and still undelivered at `t1`
  - Prior seller handoffs strictly `< t1` (30-day rolling window)
Zero future data and zero review labels are touched.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

NS_PER_30D: np.int64 = np.int64(30 * 86400 * 1_000_000_000)
NS_PER_45D: np.int64 = np.int64(45 * 86400 * 1_000_000_000)

REALTIME_CARRIER_COLS: tuple[str, ...] = (
    "route_recent_30d_late_rate",
    "dest_state_recent_30d_late_rate",
    "expected_delay_days",
    "dest_state_overdue_backlog",
    "seller_recent_30d_late_handoff",
)


def _rolling_30d_shrunk_mean(
    keys: NDArray[np.str_],
    event_ts_ns: NDArray[np.int64],
    event_val: NDArray[np.float64],
    query_ts_ns: NDArray[np.int64],
    prior: float,
    strength_m: float,
) -> NDArray[np.float64]:
    """Strictly `[t - 30d, t)` shrunk mean per group over completed historical events."""
    n = len(keys)
    out = np.full(n, prior, dtype=np.float64)
    valid_ev = (~np.isnan(event_val)) & (event_ts_ns > 0)

    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_keys[j] == s_keys[i]:
            j += 1
        idx = order[i:j]
        ev_mask = valid_ev[idx]
        if ev_mask.any():
            e_ts = event_ts_ns[idx][ev_mask]
            e_val = event_val[idx][ev_mask]
            eo = np.argsort(e_ts, kind="mergesort")
            e_ts = e_ts[eo]
            e_cum = np.concatenate([[0.0], np.cumsum(e_val[eo])])

            q_ts = query_ts_ns[idx]
            hi = np.searchsorted(e_ts, q_ts, side="left")
            lo = np.searchsorted(e_ts, q_ts - NS_PER_30D, side="left")
            cnt = (hi - lo).astype(np.float64)
            s_val = e_cum[hi] - e_cum[lo]
            out[idx] = (s_val + strength_m * prior) / (cnt + strength_m)
        i = j
    return out


def compute_realtime_carrier_features(
    mart_df: pd.DataFrame,
    orders_staging: pd.DataFrame,
    prior_late_rate: float,
    prior_transit_days: float,
    prior_late_handoff_rate: float,
) -> pd.DataFrame:
    """Compute 5 strictly `< t1` real-time carrier/corridor/depot congestion features."""
    ord_cols = orders_staging[
        [
            "order_id",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
    ]
    comb = mart_df[
        [
            "order_id",
            "primary_seller_id",
            "customer_state",
            "route_state_pair",
            "t1_cutoff_timestamp",
            "remaining_eta_days",
            "handoff_delay_pos_days",
            "y_late",
        ]
    ].merge(ord_cols, on="order_id", how="left", validate="1:1")

    t1_ns: NDArray[np.int64] = np.asarray(
        comb["t1_cutoff_timestamp"].astype("datetime64[ns]").astype("int64"),
        dtype=np.int64,
    )
    deliv_ts = comb["order_delivered_customer_date"]
    deliv_ns: NDArray[np.int64] = np.asarray(
        np.where(
            deliv_ts.isna().to_numpy(),
            np.int64(-1),
            deliv_ts.fillna(pd.Timestamp("1970-01-01"))
            .astype("datetime64[ns]")
            .astype("int64")
            .to_numpy(),
        ),
        dtype=np.int64,
    )
    est_ns: NDArray[np.int64] = np.asarray(
        comb["order_estimated_delivery_date"].astype("datetime64[ns]").astype("int64"),
        dtype=np.int64,
    )

    transit_days: NDArray[np.float64] = np.asarray(
        (comb["order_delivered_customer_date"] - comb["order_delivered_carrier_date"])
        .dt.total_seconds()
        .to_numpy(dtype=np.float64)
        / 86400.0,
        dtype=np.float64,
    )
    transit_days = np.asarray(
        np.where((transit_days >= 0.0) & (transit_days <= 120.0), transit_days, np.nan),
        dtype=np.float64,
    )

    y_late_arr: NDArray[np.float64] = np.asarray(comb["y_late"], dtype=np.float64)
    late_handoff_arr: NDArray[np.float64] = np.asarray(
        comb["handoff_delay_pos_days"].fillna(0.0) > 0.0, dtype=np.float64
    )

    route_keys = comb["route_state_pair"].astype(str).to_numpy(dtype=str)
    state_keys = comb["customer_state"].astype(str).to_numpy(dtype=str)
    sell_keys = comb["primary_seller_id"].fillna("__NONE__").astype(str).to_numpy(dtype=str)

    route_late_30d = _rolling_30d_shrunk_mean(
        route_keys, deliv_ns, y_late_arr, t1_ns, prior_late_rate, strength_m=15.0
    )
    state_late_30d = _rolling_30d_shrunk_mean(
        state_keys, deliv_ns, y_late_arr, t1_ns, prior_late_rate, strength_m=25.0
    )
    route_transit_30d = _rolling_30d_shrunk_mean(
        route_keys, deliv_ns, transit_days, t1_ns, prior_transit_days, strength_m=15.0
    )
    expected_delay = route_transit_30d - comb["remaining_eta_days"].to_numpy(dtype=np.float64)

    seller_late_ho_30d = _rolling_30d_shrunk_mean(
        sell_keys, t1_ns, late_handoff_arr, t1_ns, prior_late_handoff_rate, strength_m=10.0
    )

    # Destination state overdue depot backlog at t1 (45-day rolling est_eta window)
    overdue_cnt = np.zeros(len(comb), dtype=np.float64)
    deliv_eff = np.where(deliv_ns < 0, np.iinfo(np.int64).max, deliv_ns)
    s_order = np.argsort(state_keys, kind="mergesort")
    s_sorted = state_keys[s_order]
    i = 0
    while i < len(comb):
        j = i + 1
        while j < len(comb) and s_sorted[j] == s_sorted[i]:
            j += 1
        idx = s_order[i:j]
        st_est = est_ns[idx]
        st_del = deliv_eff[idx]
        st_t1 = t1_ns[idx]
        eo = np.argsort(st_est, kind="mergesort")
        st_est_s = st_est[eo]
        st_del_s = st_del[eo]
        for pos_k, orig_i in enumerate(idx):
            q = st_t1[pos_k]
            hi = int(np.searchsorted(st_est_s, q, side="left"))
            lo = int(np.searchsorted(st_est_s, q - NS_PER_45D, side="left"))
            if hi > lo:
                overdue_cnt[orig_i] = float(np.sum(st_del_s[lo:hi] > q))
        i = j

    return pd.DataFrame(
        {
            "order_id": comb["order_id"],
            "route_recent_30d_late_rate": route_late_30d,
            "dest_state_recent_30d_late_rate": state_late_30d,
            "expected_delay_days": expected_delay,
            "dest_state_overdue_backlog": overdue_cnt,
            "seller_recent_30d_late_handoff": seller_late_ho_30d,
        }
    )


def attach_realtime_carrier_to_splits(
    train_sc: pd.DataFrame,
    val_sc: pd.DataFrame,
    test_sc: pd.DataFrame,
    staging_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Attach 5 strictly `< t1` carrier features learning global fallback priors on Train ONLY."""
    orders_stg = pd.read_parquet(staging_dir / "orders.parquet")
    tr_orders = train_sc[["order_id"]].merge(
        orders_stg[["order_id", "order_delivered_carrier_date", "order_delivered_customer_date"]],
        on="order_id",
        how="left",
    )
    tr_transit = (
        (tr_orders["order_delivered_customer_date"] - tr_orders["order_delivered_carrier_date"])
        .dt.total_seconds()
        / 86400.0
    )
    tr_transit = tr_transit.where((tr_transit >= 0.0) & (tr_transit <= 120.0))

    prior_late = float(train_sc["y_late"].mean())
    prior_transit = float(tr_transit.median())
    prior_lh = float((train_sc["handoff_delay_pos_days"].fillna(0.0) > 0.0).mean())

    comb = pd.concat(
        [
            train_sc.assign(_sp="train"),
            val_sc.assign(_sp="val"),
            test_sc.assign(_sp="test"),
        ],
        ignore_index=True,
    )
    feats = compute_realtime_carrier_features(
        mart_df=comb,
        orders_staging=orders_stg,
        prior_late_rate=prior_late,
        prior_transit_days=prior_transit,
        prior_late_handoff_rate=prior_lh,
    )
    merged = comb.merge(feats, on="order_id", how="left", validate="1:1")
    tr_out = merged.loc[merged["_sp"] == "train"].drop(columns=["_sp"]).reset_index(drop=True)
    va_out = merged.loc[merged["_sp"] == "val"].drop(columns=["_sp"]).reset_index(drop=True)
    te_out = merged.loc[merged["_sp"] == "test"].drop(columns=["_sp"]).reset_index(drop=True)
    return tr_out, va_out, te_out
