"""TDD suite for chronological Train / Validation / Test splitting and leakage guards."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.contracts.exceptions import ContractViolationError, GrainMismatchError
from src.data.splits import (
    ChronologicalSplitConfig,
    load_chronological_splits,
    save_chronological_splits,
    split_mart_chronologically,
)


def _make_mini_mart() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4", "o5"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2017-11-15 10:00:00",
                    "2018-02-28 23:59:59",
                    "2018-03-01 00:00:00",
                    "2018-04-30 22:00:00",
                    "2018-05-01 00:00:01",
                ]
            ),
            "y_angry": [0, 1, 1, 0, 0],
        }
    )


def test_split_mart_chronologically_enforces_exact_boundaries_and_disjoint_ids() -> None:
    mart = _make_mini_mart()
    splits = split_mart_chronologically(mart)

    assert list(splits.train["order_id"]) == ["o1", "o2"]
    assert list(splits.val["order_id"]) == ["o3", "o4"]
    assert list(splits.test["order_id"]) == ["o5"]

    assert splits.train["order_purchase_timestamp"].max() < splits.val[
        "order_purchase_timestamp"
    ].min()
    assert splits.val["order_purchase_timestamp"].max() < splits.test[
        "order_purchase_timestamp"
    ].min()


def test_split_config_rejects_inverted_cutoffs() -> None:
    with pytest.raises(ContractViolationError, match="val_start"):
        ChronologicalSplitConfig(val_start="2018-05-01", test_start="2018-03-01")


def test_split_mart_fails_loud_on_empty_split_or_duplicate_order_id() -> None:
    mart = _make_mini_mart()

    # Cutoff after all timestamps -> empty test split
    with pytest.raises(ContractViolationError, match="empty"):
        split_mart_chronologically(
            mart,
            config=ChronologicalSplitConfig(val_start="2018-03-01", test_start="2019-01-01"),
        )

    # Duplicate order_id -> GrainMismatchError
    dup = pd.concat([mart, mart.iloc[[0]]], ignore_index=True)
    with pytest.raises(GrainMismatchError, match="Duplicate order_id"):
        split_mart_chronologically(dup)


def test_save_and_load_chronological_splits_roundtrip(tmp_path: Path) -> None:
    mart_path = tmp_path / "mart_orders.parquet"
    splits_dir = tmp_path / "splits"
    _make_mini_mart().to_parquet(mart_path, index=False)

    counts = save_chronological_splits(mart_path=mart_path, splits_dir=splits_dir)
    assert counts == {"train": 2, "val": 2, "test": 1}
    assert (splits_dir / "train.parquet").is_file()
    assert (splits_dir / "val.parquet").is_file()
    assert (splits_dir / "test.parquet").is_file()

    loaded = load_chronological_splits(splits_dir=splits_dir)
    assert len(loaded.train) == 2
    assert len(loaded.val) == 2
    assert len(loaded.test) == 1
