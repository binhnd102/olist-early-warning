"""TDD suite for staging -> mart order-grain assembly, FeatureBuilders, and Wipe-Out Parity."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from src.contracts.exceptions import GrainMismatchError
from src.contracts.feature_glossary import (
    FEATURE_GLOSSARY,
    Checkpoint,
    FeaturePolicy,
    select_features,
)
from src.contracts.protocols import StagingTables
from src.data.raw_to_staging import run_raw_to_staging
from src.data.staging_to_mart import (
    build_mart_from_staging_tables,
    load_staging_tables,
    run_staging_to_mart,
)
from tests.test_staging import _write_mini_raw_csvs


def _build_mini_staging(tmp_path: Path) -> tuple[Path, StagingTables]:
    raw_dir = tmp_path / "raw"
    staging_dir = tmp_path / "staging"
    raw_dir.mkdir()
    _write_mini_raw_csvs(raw_dir)
    run_raw_to_staging(raw_dir=raw_dir, staging_dir=staging_dir)
    return staging_dir, load_staging_tables(staging_dir)


def test_staging_to_mart_preserves_exact_order_grain_and_computes_features(
    tmp_path: Path,
) -> None:
    staging_dir, _ = _build_mini_staging(tmp_path)
    mart_path = tmp_path / "mart" / "mart_orders.parquet"

    mart = run_staging_to_mart(staging_dir=staging_dir, mart_path=mart_path)
    assert mart_path.is_file()
    assert len(mart) == 2
    assert list(mart["order_id"]) == ["o1", "o2"]

    # Confirm zero Empirical Bayes columns in mart
    for col in mart.columns:
        assert FEATURE_GLOSSARY[col].policy != FeaturePolicy.EMPIRICAL_BAYES

    # Check o1 (multi-item, multi-seller SP->SP / BA->SP, delivered on time, 5-star review)
    row_o1 = mart.loc[mart["order_id"] == "o1"].iloc[0]
    assert bool(row_o1["has_items"]) is True
    assert row_o1["n_items"] == 2
    assert row_o1["n_sellers"] == 2
    assert bool(row_o1["is_multi_seller"]) is True
    assert row_o1["total_price"] == pytest.approx(200.0)
    assert row_o1["total_freight"] == pytest.approx(30.5)
    assert row_o1["payment_total_value"] == pytest.approx(230.5)
    assert bool(row_o1["has_voucher_payment"]) is True
    assert row_o1["seller_handoff_delay_days"] == pytest.approx(-1.84375, rel=1e-3)
    assert row_o1["handoff_delay_pos_days"] == pytest.approx(0.0)
    assert row_o1["route_state_pair"] == "SP->SP"
    assert row_o1["dispatch_pct_of_eta"] > 0.0
    assert row_o1["seller_orders_prev_24h"] == 0
    assert row_o1["seller_orders_prev_7d"] == 0
    assert row_o1["seller_open_orders_at_t0"] == 0
    assert bool(row_o1["is_missing_carrier_handoff"]) is False
    assert row_o1["y_angry"] == 0
    assert row_o1["y_late"] == 0

    # Check o2 (canceled order with 0 items & 1-star review -> kept in spine, y_angry=1, y_late=1!)
    row_o2 = mart.loc[mart["order_id"] == "o2"].iloc[0]
    assert bool(row_o2["has_items"]) is False
    assert row_o2["n_items"] == 0
    assert bool(row_o2["is_missing_carrier_handoff"]) is True
    assert bool(row_o2["is_undelivered"]) is True
    assert row_o2["y_angry"] == 1
    assert row_o2["y_late"] == 1


def test_wipe_out_parity_proves_zero_t2_leakage(tmp_path: Path) -> None:
    """Wiping all T2 post-outcome fields from staging yields bit-identical T0 & T1 features."""
    _, staging = _build_mini_staging(tmp_path)
    mart_full = build_mart_from_staging_tables(staging)

    wiped_orders = staging.orders.copy()
    wiped_orders["order_delivered_customer_date"] = pd.NaT
    wiped_orders["order_status"] = "processing"
    wiped_reviews = staging.order_reviews.iloc[0:0].copy()

    wiped_staging = replace(staging, orders=wiped_orders, order_reviews=wiped_reviews)
    mart_wiped = build_mart_from_staging_tables(wiped_staging)

    x_t0_full = select_features(mart_full, max_checkpoint=Checkpoint.T0)
    x_t0_wiped = select_features(mart_wiped, max_checkpoint=Checkpoint.T0)
    pd.testing.assert_frame_equal(x_t0_full, x_t0_wiped)

    x_t1_full = select_features(mart_full, max_checkpoint=Checkpoint.T1)
    x_t1_wiped = select_features(mart_wiped, max_checkpoint=Checkpoint.T1)
    pd.testing.assert_frame_equal(x_t1_full, x_t1_wiped)


def test_custom_feature_builder_fails_loud_on_grain_explosion(tmp_path: Path) -> None:
    """Open/Closed check: duplicate order_id in a plugin raises GrainMismatchError."""
    _, staging = _build_mini_staging(tmp_path)

    class BrokenExplodingBuilder:
        name = "broken_builder"

        def build(self, spine: pd.DataFrame, tables: StagingTables) -> pd.DataFrame:
            dup = pd.concat([spine[["order_id"]], spine[["order_id"]]], ignore_index=True)
            dup["promised_eta_days"] = 5.0
            return dup

    with pytest.raises(GrainMismatchError, match="broken_builder"):
        build_mart_from_staging_tables(staging, builders=(BrokenExplodingBuilder(),))


def test_live_workload_spike_builder_enforces_strict_less_than_t_boundary(tmp_path: Path) -> None:
    """Verify seller_orders_prev_24h/7d and open backlog never count future or shipped orders."""
    from src.features.workload_features import LiveWorkloadSpikeBuilder

    _, staging = _build_mini_staging(tmp_path)
    spine = pd.DataFrame(
        {
            "order_id": ["a1", "a2", "a3"],
            "primary_seller_id": ["s1", "s1", "s1"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-03-01 10:00:00", "2018-03-01 20:00:00", "2018-03-05 10:00:00"]
            ),
        }
    )
    orders_mini = pd.DataFrame(
        {
            "order_id": ["a1", "a2", "a3"],
            # a1 ships on Mar 02 (still open at a2 on Mar 01 20:00, already shipped by a3 on Mar 05)
            "order_delivered_carrier_date": pd.to_datetime(
                pd.Series(["2018-03-02 12:00:00", None, None])
            ),
        }
    )
    tables = replace(staging, orders=orders_mini)
    out = LiveWorkloadSpikeBuilder().build(spine=spine, tables=tables)

    assert list(out["seller_orders_prev_24h"]) == [0, 1, 0]
    assert list(out["seller_orders_prev_7d"]) == [0, 1, 2]
    # At a2: a1 is unshipped (open=1). At a3: a1 shipped, a2 still unshipped (open=1).
    assert list(out["seller_open_orders_at_t0"]) == [0, 1, 1]
