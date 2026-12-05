"""Capacity-elbow threshold tuning, 3-layer evaluation metrics, temporal CV, and plots."""

from __future__ import annotations

from src.evaluation.metrics import (
    ExperimentResult,
    SplitMetrics,
    TopKMetrics,
    compute_ece,
    evaluate_predictions,
    get_git_sha,
    top_k_metrics,
)
from src.evaluation.temporal_cv import CVSummary, iter_temporal_folds, summarize_cv_folds

__all__ = [
    "CVSummary",
    "ExperimentResult",
    "SplitMetrics",
    "TopKMetrics",
    "compute_ece",
    "evaluate_predictions",
    "get_git_sha",
    "iter_temporal_folds",
    "summarize_cv_folds",
    "top_k_metrics",
]
