"""Expanding-window temporal cross-validation (`TimeSeriesSplit`) inside Train."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TypedDict

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import TimeSeriesSplit

from src.contracts.exceptions import ContractViolationError, LeakageViolationError
from src.evaluation.metrics import SplitMetrics


class CVSummary(TypedDict):
    """Aggregated mean/std metrics across expanding-window temporal CV folds."""

    n_splits: int
    roc_auc_mean: float
    roc_auc_std: float
    pr_auc_mean: float
    pr_auc_std: float
    brier_mean: float
    brier_std: float
    p_at_05_mean: float
    p_at_10_mean: float
    p_at_20_mean: float
    fold_metrics: list[SplitMetrics]


def iter_temporal_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    timestamp_col: str = "order_purchase_timestamp",
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Yield expanding-window `(train_idx, val_idx)` folds with fail-loud temporal checks."""
    if n_splits < 2:
        raise ContractViolationError(f"n_splits must be >= 2, got {n_splits}")
    if timestamp_col not in df.columns:
        raise ContractViolationError(f"DataFrame missing timestamp column '{timestamp_col}'")

    ts = pd.to_datetime(df[timestamp_col])
    if ts.isna().any():
        raise ContractViolationError(f"Null timestamp(s) found in '{timestamp_col}'")
    if not ts.is_monotonic_increasing:
        raise LeakageViolationError(
            f"Train DataFrame must be chronologically sorted by '{timestamp_col}' "
            "before running TimeSeriesSplit"
        )

    splitter = TimeSeriesSplit(n_splits=n_splits)
    for tr_idx, va_idx in splitter.split(df):
        tr_arr = np.asarray(tr_idx, dtype=np.intp)
        va_arr = np.asarray(va_idx, dtype=np.intp)
        if ts.iloc[tr_arr].max() > ts.iloc[va_arr].min():
            raise LeakageViolationError("Temporal fold leak: train max timestamp > val min")
        yield tr_arr, va_arr


def summarize_cv_folds(fold_metrics: list[SplitMetrics]) -> CVSummary:
    """Aggregate per-fold SplitMetrics into mean and std summary statistics."""
    if not fold_metrics:
        raise ContractViolationError("Cannot summarize empty fold_metrics list")

    rocs = np.array([m["roc_auc"] for m in fold_metrics], dtype=np.float64)
    prs = np.array([m["pr_auc"] for m in fold_metrics], dtype=np.float64)
    briers = np.array([m["brier_score"] for m in fold_metrics], dtype=np.float64)
    p05 = np.array([m["top_k"]["k05"]["precision"] for m in fold_metrics], dtype=np.float64)
    p10 = np.array([m["top_k"]["k10"]["precision"] for m in fold_metrics], dtype=np.float64)
    p20 = np.array([m["top_k"]["k20"]["precision"] for m in fold_metrics], dtype=np.float64)

    return CVSummary(
        n_splits=len(fold_metrics),
        roc_auc_mean=round(float(rocs.mean()), 4),
        roc_auc_std=round(float(rocs.std(ddof=0)), 4),
        pr_auc_mean=round(float(prs.mean()), 4),
        pr_auc_std=round(float(prs.std(ddof=0)), 4),
        brier_mean=round(float(briers.mean()), 4),
        brier_std=round(float(briers.std(ddof=0)), 4),
        p_at_05_mean=round(float(p05.mean()), 4),
        p_at_10_mean=round(float(p10.mean()), 4),
        p_at_20_mean=round(float(p20.mean()), 4),
        fold_metrics=fold_metrics,
    )
