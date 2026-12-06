"""Structured 3-output inference contract for Marketplace Operations.

Every scored order returns three concrete outputs:
  1. Calibrated / raw likelihood of an angry customer (`p_angry`, `risk_tier`)
  2. Explainable reason (`logistics_share_pct` vs `quality_share_pct` + top-3 SHAP drivers)
  3. Prescribed Ops action (`prescribed_ops_action`) routed by stage & reason
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from src.evaluation.capacity_elbow import CascadePolicy, compute_t0_lcb, prescribe_ops_action
from src.models.cascade import CascadePredictions
from src.models.shap_explainer import _extract_positive_shap

HUMAN_LABELS: dict[str, str] = {
    "dispatch_pct_of_eta": "dispatch consumed % of promised ETA",
    "route_state_pair": "origin->destination corridor",
    "handoff_delay_pos_days": "missed shipping deadline (days late)",
    "carrier_dispatch_lag_days": "days from checkout to carrier handoff",
    "n_items": "multi-item basket size",
    "primary_category_en": "product category",
    "route_recent_30d_late_rate": "corridor 30d late delivery rate",
    "dest_state_overdue_backlog": "destination depot overdue backlog",
    "dest_state_recent_30d_late_rate": "destination state 30d late rate",
    "expected_delay_days": "expected transit overrun vs remaining ETA",
    "seller_open_orders_at_t0": "seller unshipped warehouse backlog",
    "total_freight": "high freight cost",
    "min_description_length": "sparse product description",
    "min_product_photos_qty": "few listing photos",
    "n_sellers": "multi-seller split shipment",
    "max_product_weight_g": "heavy item weight",
    "max_product_volume_cm3": "bulky package volume",
}


@dataclass(frozen=True, slots=True)
class OrderRiskPrediction:
    """Complete 3-output inference record for a single order."""

    order_id: str
    archetype: str
    alert_stage: str
    risk_tier: str
    # Output 1: Probability
    p_angry: float
    p_severe_late: float
    # Output 2: Reason (Logistics vs Quality + Top-3 SHAP drivers)
    primary_reason: str
    logistics_share_pct: float
    quality_share_pct: float
    top_3_shap_drivers: str
    # Output 3: Prescribed Ops Action
    prescribed_ops_action: str
    actual_y_angry: int | None = None


def _classify_risk_tier(flagged: bool, p_angry: float) -> str:
    if not flagged:
        return "NORMAL"
    if p_angry >= 0.45:
        return "CRITICAL"
    return "HIGH_WATCH"


def _format_shap_reason(
    sv_row: np.ndarray,
    feature_names: tuple[str, ...],
) -> str:
    top3 = np.argsort(-np.abs(sv_row))[:3]
    parts: list[str] = []
    for idx in top3:
        fname = feature_names[int(idx)]
        label = HUMAN_LABELS.get(fname, fname)
        parts.append(f"{label} ({sv_row[int(idx)]:+.2f})")
    return "; ".join(parts)


def build_order_predictions(
    indices: np.ndarray,
    archetype_labels: list[str],
    preds: CascadePredictions,
    policy: CascadePolicy,
    shap_model: lgb.LGBMClassifier,
    x_t1: pd.DataFrame,
    feature_names: tuple[str, ...],
) -> list[OrderRiskPrediction]:
    """Produce structured 3-output `OrderRiskPrediction` objects for selected order indices."""
    if len(indices) == 0:
        return []

    explainer = shap.TreeExplainer(shap_model)
    sv_mat = _extract_positive_shap(explainer.shap_values(x_t1.iloc[indices]))

    lcb_t0 = compute_t0_lcb(preds.p_t0_raw, preds.std_t0)
    results: list[OrderRiskPrediction] = []
    for pos, idx in enumerate(indices):
        i = int(idx)
        flag_t0 = bool(lcb_t0[i] >= policy.tau_high_lcb)
        flag_t1 = (not flag_t0) and bool(preds.p_t1_raw[i] >= policy.p_star_t1)
        flagged = flag_t0 or flag_t1
        stage = "T0" if flag_t0 else ("T1" if flag_t1 else "NONE")
        p_angry = float(preds.p_t0_raw[i] if flag_t0 else preds.p_t1_raw[i])
        log_share = float(preds.logistics_risk_share[i])
        primary_reason = (
            "Logistics / Delivery Delay"
            if log_share >= 0.55
            else "On-Time Seller / Product Quality"
        )
        results.append(
            OrderRiskPrediction(
                order_id=str(preds.order_ids[i]),
                archetype=archetype_labels[pos],
                alert_stage=stage,
                risk_tier=_classify_risk_tier(flagged, p_angry),
                p_angry=round(p_angry, 4),
                p_severe_late=round(float(preds.p_severe_late[i]), 4),
                primary_reason=primary_reason if flagged else "Low Risk",
                logistics_share_pct=round(log_share * 100.0, 1),
                quality_share_pct=round((1.0 - log_share) * 100.0, 1),
                top_3_shap_drivers=_format_shap_reason(sv_mat[pos], feature_names),
                prescribed_ops_action=prescribe_ops_action(flagged, stage, log_share),
                actual_y_angry=int(preds.y_true[i]),
            )
        )
    return results


def select_archetype_showcase_indices(
    preds: CascadePredictions,
    policy: CascadePolicy,
    per_group: int = 3,
) -> tuple[np.ndarray, list[str]]:
    """Pick representative orders across all 4 Ops archetypes: T0, T1-Logistics, T1-Quality, OK."""
    lcb_t0 = compute_t0_lcb(preds.p_t0_raw, preds.std_t0)
    flag_t0 = lcb_t0 >= policy.tau_high_lcb
    flag_t1 = (~flag_t0) & (preds.p_t1_raw >= policy.p_star_t1)
    t1_log = flag_t1 & (preds.logistics_risk_share >= 0.55)
    t1_qual = flag_t1 & (preds.logistics_risk_share < 0.55)
    normal = (~flag_t0) & (~flag_t1)

    picked_idx: list[int] = []
    picked_lbl: list[str] = []

    groups: tuple[tuple[str, np.ndarray, np.ndarray], ...] = (
        ("T0 Early Action", np.flatnonzero(flag_t0), -preds.p_t0_raw),
        ("T1 Logistics Risk", np.flatnonzero(t1_log), -preds.p_t1_raw),
        ("T1 On-Time Quality Risk", np.flatnonzero(t1_qual), -preds.p_t1_raw),
        ("Healthy / No Action", np.flatnonzero(normal), preds.p_t1_raw),
    )
    for label, pool, sort_score in groups:
        if len(pool) == 0:
            continue
        chosen = pool[np.argsort(sort_score[pool])[:per_group]]
        for idx in chosen:
            picked_idx.append(int(idx))
            picked_lbl.append(label)

    return np.array(picked_idx, dtype=np.intp), picked_lbl


def predictions_to_dataframe(records: list[OrderRiskPrediction]) -> pd.DataFrame:
    """Convert structured `OrderRiskPrediction` records into a clean DataFrame."""
    return pd.DataFrame([asdict(r) for r in records])
