"""Assumption-free Manager Capacity Elbow Policy for the 2-Stage T0 -> T1 Cascade.

Given Ops daily budget K% and a T0 Early-Action Precision Floor (no magic dollar numbers!):
  1. Computes bootstrap lower-confidence bound `lcb_T0 = p_T0 - 1.64 * std_T0` so uncertain
     orders automatically defer to T1.
  2. Allocates T0 the largest slice `k_T0 <= K` whose Val Precision stays >= `t0_precision_floor`.
  3. Allocates remaining budget `k_T1 = K - k_T0` to T1 on deferred orders (`lcb_T0 < tau_high`).
  4. Freezes `(tau_high, p_star)` from Validation and evaluates once on untouched Holdout Test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

Z_90_ONE_SIDED: float = 1.6449


@dataclass(frozen=True, slots=True)
class CascadePolicy:
    """Frozen validation-selected thresholds for a fixed Ops capacity budget K."""

    tier_name: str
    k_frac: float
    t0_precision_floor: float
    tau_high_lcb: float
    p_star_t1: float
    k_t0_frac: float
    k_t1_frac: float


class CascadeEvalMetrics(TypedDict):
    """Ops-ready evaluation readout for a single Operating Menu row."""

    tier_name: str
    k_budget_pct: float
    n_orders: int
    n_flagged_t0: int
    n_flagged_t1: int
    n_flagged_total: int
    flagged_pct: float
    tp_t0: int
    tp_t1: int
    tp_total: int
    precision_t0: float
    precision_t1: float
    combined_precision: float
    combined_recall: float
    combined_lift: float
    tau_high_lcb: float
    p_star_t1: float


def compute_t0_lcb(
    p_t0: NDArray[np.float64],
    std_t0: NDArray[np.float64],
    z: float = Z_90_ONE_SIDED,
) -> NDArray[np.float64]:
    """Conservative lower confidence bound so noisy T0 estimates defer to T1."""
    return np.clip(p_t0 - z * std_t0, 0.0, 1.0)


def fit_cascade_thresholds(
    y_val: NDArray[np.int64],
    p_t0_val: NDArray[np.float64],
    std_t0_val: NDArray[np.float64],
    p_t1_val: NDArray[np.float64],
    k_frac: float,
    t0_precision_floor: float = 0.45,
    tier_name: str = "Recommended",
) -> CascadePolicy:
    """Select `(tau_high_lcb, p_star_t1)` strictly on Validation for daily budget `k_frac`."""
    n = len(y_val)
    lcb_t0 = compute_t0_lcb(p_t0_val, std_t0_val)
    order_t0 = np.argsort(-lcb_t0, kind="mergesort")

    # Walk T0 LCB precision curve in 0.5% steps up to min(k_frac, 0.5 * k_frac)
    max_t0_frac = min(k_frac, max(0.01, 0.5 * k_frac))
    best_tau = 1.01  # default: defer all to T1 if T0 never meets floor

    step_grid = np.arange(0.005, max_t0_frac + 1e-9, 0.005)
    for frac in step_grid:
        cnt = max(1, int(round(n * float(frac))))
        prec = float(y_val[order_t0[:cnt]].mean())
        if prec >= t0_precision_floor:
            best_tau = float(lcb_t0[order_t0[cnt - 1]])

    flagged_t0 = lcb_t0 >= best_tau
    n_t0 = int(flagged_t0.sum())
    actual_k_t0 = n_t0 / float(n)
    target_total = max(1, int(round(n * k_frac)))
    rem_slots = max(0, target_total - n_t0)

    deferred_idx = np.flatnonzero(~flagged_t0)
    if rem_slots == 0 or len(deferred_idx) == 0:
        p_star = 1.01
        actual_k_t1 = 0.0
    else:
        def_scores = p_t1_val[deferred_idx]
        def_order = np.argsort(-def_scores, kind="mergesort")
        pick_cnt = min(rem_slots, len(deferred_idx))
        p_star = float(def_scores[def_order[pick_cnt - 1]])
        actual_k_t1 = pick_cnt / float(n)

    return CascadePolicy(
        tier_name=tier_name,
        k_frac=k_frac,
        t0_precision_floor=t0_precision_floor,
        tau_high_lcb=round(best_tau, 4),
        p_star_t1=round(p_star, 4),
        k_t0_frac=round(actual_k_t0, 4),
        k_t1_frac=round(actual_k_t1, 4),
    )


def evaluate_cascade_policy(
    y_true: NDArray[np.int64],
    p_t0: NDArray[np.float64],
    std_t0: NDArray[np.float64],
    p_t1: NDArray[np.float64],
    policy: CascadePolicy,
) -> CascadeEvalMetrics:
    """Apply frozen `(tau_high_lcb, p_star_t1)` to Val or untouched Holdout Test."""
    n = len(y_true)
    n_pos = int(y_true.sum())
    base_rate = float(n_pos / n) if n > 0 else 0.0

    lcb_t0 = compute_t0_lcb(p_t0, std_t0)
    flag_t0 = lcb_t0 >= policy.tau_high_lcb
    flag_t1 = (~flag_t0) & (p_t1 >= policy.p_star_t1)
    flag_any = flag_t0 | flag_t1

    n_t0 = int(flag_t0.sum())
    n_t1 = int(flag_t1.sum())
    n_tot = int(flag_any.sum())

    tp_t0 = int(y_true[flag_t0].sum()) if n_t0 > 0 else 0
    tp_t1 = int(y_true[flag_t1].sum()) if n_t1 > 0 else 0
    tp_tot = tp_t0 + tp_t1

    prec_t0 = float(tp_t0 / n_t0) if n_t0 > 0 else 0.0
    prec_t1 = float(tp_t1 / n_t1) if n_t1 > 0 else 0.0
    comb_prec = float(tp_tot / n_tot) if n_tot > 0 else 0.0
    comb_rec = float(tp_tot / n_pos) if n_pos > 0 else 0.0
    comb_lift = float(comb_prec / base_rate) if base_rate > 0.0 else 0.0

    return CascadeEvalMetrics(
        tier_name=policy.tier_name,
        k_budget_pct=round(policy.k_frac * 100.0, 1),
        n_orders=n,
        n_flagged_t0=n_t0,
        n_flagged_t1=n_t1,
        n_flagged_total=n_tot,
        flagged_pct=round(n_tot / float(n) * 100.0, 2),
        tp_t0=tp_t0,
        tp_t1=tp_t1,
        tp_total=tp_tot,
        precision_t0=round(prec_t0, 4),
        precision_t1=round(prec_t1, 4),
        combined_precision=round(comb_prec, 4),
        combined_recall=round(comb_rec, 4),
        combined_lift=round(comb_lift, 4),
        tau_high_lcb=policy.tau_high_lcb,
        p_star_t1=policy.p_star_t1,
    )


def prescribe_ops_action(flagged: bool, stage: str, logistics_share: float) -> str:
    """Map alert stage + 3-state logistics-vs-quality share into a concrete Ops playbook action."""
    if not flagged:
        return "No action — preserve Ops capacity for higher-risk orders."
    if stage == "T0":
        return "Act early (T0 ~10d runway): nudge seller on dispatch SLA & add ETA buffer."
    if logistics_share >= 0.55:
        return "Escalate carrier (T1 ~5d runway) & send proactive ETA delay update to customer."
    return "Do not expedite shipping — audit seller/SKU quality & schedule post-delivery check-in."
