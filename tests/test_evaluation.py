"""TDD suite for 3-layer evaluation metrics (Ops Top-K, Calibration, PR/ROC-AUC)."""

from __future__ import annotations

import numpy as np
import pytest

from src.contracts.exceptions import ContractViolationError
from src.evaluation.metrics import compute_ece, evaluate_predictions, top_k_metrics


def test_top_k_metrics_exact_precision_recall_lift_and_tp() -> None:
    # 10 orders, 3 positive (30% base rate). Top 20% = top 2 highest scores -> both are positive!
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    y_prob = np.array([0.05, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.85, 0.92])

    m20 = top_k_metrics(y_true=y_true, y_prob=y_prob, k_frac=0.20)
    assert m20["n_flagged"] == 2
    assert m20["tp"] == 2
    assert m20["precision"] == pytest.approx(1.0)
    assert m20["recall"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert m20["lift"] == pytest.approx(1.0 / 0.30, abs=1e-4)


def test_evaluate_predictions_returns_all_three_layers() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    y_prob = np.array([0.05, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.65, 0.85, 0.92])

    res = evaluate_predictions(y_true=y_true, y_prob=y_prob, k_fracs=(0.10, 0.20))
    assert res["n_samples"] == 10
    assert res["n_positive"] == 3
    assert res["base_rate"] == pytest.approx(0.30)
    assert res["roc_auc"] == pytest.approx(1.0)
    assert res["pr_auc"] == pytest.approx(1.0)
    assert 0.0 <= res["brier_score"] <= 1.0
    assert 0.0 <= res["ece"] <= 1.0
    assert "k10" in res["top_k"]
    assert "k20" in res["top_k"]


def test_compute_ece_zero_for_perfectly_calibrated_predictions() -> None:
    y_true = np.array([0, 1, 0, 1], dtype=np.int64)
    y_prob = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    assert compute_ece(y_true=y_true, y_prob=y_prob, n_bins=5) == pytest.approx(0.0)


def test_constant_predictor_tie_breaking_avoids_order_bias() -> None:
    # Chronologically ordered labels: all 1s at the start, all 0s at the end
    y_true = np.array([1] * 20 + [0] * 80, dtype=np.int64)
    y_prob = np.full(100, 0.20, dtype=np.float64)
    m20 = top_k_metrics(y_true=y_true, y_prob=y_prob, k_frac=0.20)
    # Without random tie-breaking this would falsely hit precision=1.0 (5.0x lift)
    assert m20["precision"] < 0.50


def test_evaluate_predictions_fails_loud_on_invalid_probabilities_or_length() -> None:
    y_true = np.array([0, 1], dtype=np.int64)
    with pytest.raises(ContractViolationError, match="length"):
        evaluate_predictions(y_true=y_true, y_prob=np.array([0.5]))

    with pytest.raises(ContractViolationError, match="bounds"):
        evaluate_predictions(y_true=y_true, y_prob=np.array([-0.1, 0.5]))
