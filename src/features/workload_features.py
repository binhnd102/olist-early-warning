"""Modular FeatureBuilder for strictly `< t` live seller workload spikes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.contracts.protocols import StagingTables

NS_PER_24H: np.int64 = np.int64(24 * 3600 * 1_000_000_000)
NS_PER_7D: np.int64 = np.int64(7 * 24 * 3600 * 1_000_000_000)


class LiveWorkloadSpikeBuilder:
    """Computes strictly `< t` seller order surges and unshipped warehouse backlog at T0."""

    @property
    def name(self) -> str:
        return "live_workload_spikes_t0"

    def build(self, spine: pd.DataFrame, tables: StagingTables) -> pd.DataFrame:
        ord_carrier = tables.orders[["order_id", "order_delivered_carrier_date"]]
        work = (
            spine[["order_id", "primary_seller_id", "order_purchase_timestamp"]]
            .merge(ord_carrier, on="order_id", how="left", validate="1:1")
            .copy()
        )

        # Deterministic sort by (seller, purchase_ts, order_id)
        work["_has_seller"] = work["primary_seller_id"].notna()
        work["_seller_key"] = work["primary_seller_id"].fillna("__NO_SELLER__").astype(str)
        work = work.sort_values(
            by=["_seller_key", "order_purchase_timestamp", "order_id"],
            ascending=[True, True, True],
        ).reset_index(drop=True)

        n = len(work)
        ts_ns = work["order_purchase_timestamp"].astype("datetime64[ns]").astype("int64").to_numpy()
        # Unshipped orders have carrier_ns = max int64 (still open at any future purchase time t)
        carrier_series = work["order_delivered_carrier_date"]
        carrier_ns = np.where(
            carrier_series.isna().to_numpy(),
            np.iinfo(np.int64).max,
            carrier_series.fillna(pd.Timestamp("1970-01-01"))
            .astype("datetime64[ns]")
            .astype("int64")
            .to_numpy(),
        )
        sellers = work["_seller_key"].to_numpy()
        has_seller = work["_has_seller"].to_numpy()

        cnt_24h = np.zeros(n, dtype=np.int64)
        cnt_7d = np.zeros(n, dtype=np.int64)
        open_backlog = np.zeros(n, dtype=np.int64)

        # Process each seller slice independently with strict `< ts_ns[i]` boundaries
        i = 0
        while i < n:
            j = i + 1
            while j < n and sellers[j] == sellers[i]:
                j += 1

            if has_seller[i]:
                sl_ts = ts_ns[i:j]
                sl_car = carrier_ns[i:j]
                m = j - i
                # Sorted carrier timestamps for O(log m) count of prior orders shipped <= t
                p24 = 0
                p7 = 0
                for k in range(m):
                    t_cur = sl_ts[k]
                    while p24 < k and (t_cur - sl_ts[p24]) > NS_PER_24H:
                        p24 += 1
                    while p7 < k and (t_cur - sl_ts[p7]) > NS_PER_7D:
                        p7 += 1
                    # Strict `< t_cur`: exclude any prior order with identical timestamp
                    k_strict = k
                    while k_strict > p7 and sl_ts[k_strict - 1] == t_cur:
                        k_strict -= 1
                    cnt_24h[i + k] = max(0, k_strict - p24)
                    cnt_7d[i + k] = max(0, k_strict - p7)
                    if k_strict > 0:
                        # Prior orders (< t_cur) not yet handed to carrier by t_cur
                        open_backlog[i + k] = int(np.sum(sl_car[:k_strict] > t_cur))

            i = j

        out = pd.DataFrame(
            {
                "order_id": work["order_id"],
                "seller_orders_prev_24h": cnt_24h,
                "seller_orders_prev_7d": cnt_7d,
                "seller_open_orders_at_t0": open_backlog,
            }
        )
        return spine[["order_id"]].merge(out, on="order_id", how="left", validate="1:1")
