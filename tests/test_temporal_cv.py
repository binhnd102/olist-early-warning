"""TDD suite for 5-fold expanding-window TimeSeriesSplit CV inside Train."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.contracts.exceptions import LeakageViolationError
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.temporal_cv import iter_temporal_folds, summarize_cv_folds


def test_iter_temporal_folds_enforces_expanding_past_to_future_order() -> None:
    ts = pd.date_range("2017-01-01", periods=120, freq="D")
    df = pd.DataFrame({"order_id": [f"o{i}" for i in range(120)], "order_purchase_timestamp": ts})

    folds = list(iter_temporal_folds(df, n_splits=5))
    assert len(folds) == 5

    prev_train_len = 0
    for tr_idx, va_idx in folds:
        assert len(tr_idx) > prev_train_len
        prev_train_len = len(tr_idx)
        assert df.iloc[tr_idx]["order_purchase_timestamp"].max() <= df.iloc[va_idx][
            "order_purchase_timestamp"
        ].min()
        assert set(tr_idx).isdisjoint(set(va_idx))


def test_iter_temporal_folds_fails_loud_when_train_is_not_chronological() -> None:
    df = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4", "o5", "o6"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2018-02-01",
                    "2017-05-01",  # out of chronological order!
                    "2018-02-03",
                    "2018-02-04",
                    "2018-02-05",
                    "2018-02-06",
                ]
            ),
        }
    )
    with pytest.raises(LeakageViolationError, match="chronologically sorted"):
        list(iter_temporal_folds(df, n_splits=3))


def test_summarize_cv_folds_computes_mean_and_std() -> None:
    y = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    p1 = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9], dtype=np.float64)
    p2 = np.array([0.1, 0.2, 0.6, 0.4, 0.7, 0.9], dtype=np.float64)

    m1 = evaluate_predictions(y, p1)
    m2 = evaluate_predictions(y, p2)
    summary = summarize_cv_folds([m1, m2])

    assert summary["n_splits"] == 2
    assert summary["roc_auc_mean"] == pytest.approx((m1["roc_auc"] + m2["roc_auc"]) / 2.0, abs=1e-4)
    assert summary["roc_auc_std"] >= 0.0
    assert len(summary["fold_metrics"]) == 2
