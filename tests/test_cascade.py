"""TDD suite for Capacity Elbow Policy, 2-stage T0 -> T1 Cascade, and Ops action routing."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.capacity_elbow import (
    evaluate_cascade_policy,
    fit_cascade_thresholds,
    prescribe_ops_action,
)


def test_fit_and_evaluate_cascade_respects_budget_and_defers_uncertain_t0() -> None:
    rng = np.random.default_rng(7)
    n = 200
    y_true = np.zeros(n, dtype=np.int64)
    y_true[:30] = 1  # 15% base rate

    # High-confidence T0 scores for first 6 positives, noisy/low for the rest
    p_t0 = rng.uniform(0.05, 0.25, size=n)
    std_t0 = np.full(n, 0.04, dtype=np.float64)
    p_t0[:6] = 0.85
    std_t0[:6] = 0.02  # tight uncertainty -> high LCB -> caught at T0!
    p_t0[6:10] = 0.80
    std_t0[6:10] = 0.35  # high uncertainty -> LCB drops -> deferred to T1!

    # Sharp T1 scores for positives 6..25
    p_t1 = rng.uniform(0.05, 0.20, size=n)
    p_t1[:24] = 0.78

    policy = fit_cascade_thresholds(
        y_val=y_true,
        p_t0_val=p_t0,
        std_t0_val=std_t0,
        p_t1_val=p_t1,
        k_frac=0.10,
        t0_precision_floor=0.50,
    )
    assert policy.k_t0_frac > 0.0
    assert policy.k_t0_frac + policy.k_t1_frac == pytest.approx(0.10, abs=0.015)

    metrics = evaluate_cascade_policy(
        y_true=y_true,
        p_t0=p_t0,
        std_t0=std_t0,
        p_t1=p_t1,
        policy=policy,
    )
    assert metrics["n_flagged_total"] == metrics["n_flagged_t0"] + metrics["n_flagged_t1"]
    assert metrics["n_flagged_t0"] >= 4
    assert metrics["combined_precision"] >= 0.70
    assert metrics["combined_lift"] >= 4.0


def test_prescribe_ops_action_routes_logistics_vs_quality_vs_no_action() -> None:
    assert "carrier" in prescribe_ops_action(
        flagged=True, stage="T1", logistics_share=0.75
    ).lower()
    assert "quality" in prescribe_ops_action(
        flagged=True, stage="T1", logistics_share=0.25
    ).lower()
    assert "early" in prescribe_ops_action(
        flagged=True, stage="T0", logistics_share=0.60
    ).lower()
    assert "no action" in prescribe_ops_action(
        flagged=False, stage="NONE", logistics_share=0.50
    ).lower()
