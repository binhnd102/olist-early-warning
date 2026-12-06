"""TreeSHAP global importance and per-order Ops reason-code generation."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import shap
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.capacity_elbow import CascadePolicy, compute_t0_lcb, prescribe_ops_action
from src.models.cascade import CascadePredictions


def _extract_positive_shap(raw_shap: object) -> NDArray[np.float64]:
    if isinstance(raw_shap, list):
        return np.asarray(raw_shap[-1], dtype=np.float64)
    arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.ndim == 3:
        return np.asarray(arr[:, :, -1], dtype=np.float64)
    return arr


def generate_shap_artefacts(
    shap_model: lgb.LGBMClassifier,
    x_test: pd.DataFrame,
    feature_names: tuple[str, ...],
    test_preds: CascadePredictions,
    recommended_policy: CascadePolicy,
    out_plot_path: Path,
    out_alerts_csv: Path,
    sample_size: int = 2000,
    top_n_alerts: int = 25,
) -> pd.DataFrame:
    """Compute global TreeSHAP bar chart and top per-order Ops alerts with top-3 reason codes."""
    rng = np.random.default_rng(42)
    n = len(x_test)
    sample_idx = rng.choice(n, size=min(sample_size, n), replace=False)

    explainer = shap.TreeExplainer(shap_model)
    sv_sample = _extract_positive_shap(explainer.shap_values(x_test.iloc[sample_idx]))
    mean_abs = np.abs(sv_sample).mean(axis=0)
    top_k = np.argsort(-mean_abs)[:12][::-1]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.barh(
        [feature_names[int(i)] for i in top_k],
        [float(mean_abs[int(i)]) for i in top_k],
        color="#2563eb",
        alpha=0.88,
    )
    ax.set_xlabel("Mean |SHAP value| (log-odds impact on y_angry, Holdout Test sample)")
    ax.set_title("Top-12 Global T1 Risk Drivers (TreeSHAP)")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    out_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot_path, dpi=150)
    plt.close(fig)

    # Generate top-N concrete Ops alerts (mix of T0 early-action + T1 logistics + T1 quality)
    lcb_t0 = compute_t0_lcb(test_preds.p_t0_raw, test_preds.std_t0)
    flag_t0 = lcb_t0 >= recommended_policy.tau_high_lcb
    flag_t1 = (~flag_t0) & (test_preds.p_t1_raw >= recommended_policy.p_star_t1)

    t1_idx = np.flatnonzero(flag_t1)
    top_t1_order = t1_idx[np.argsort(-test_preds.p_t1_raw[t1_idx])[:top_n_alerts]]
    sv_alerts = _extract_positive_shap(explainer.shap_values(x_test.iloc[top_t1_order]))

    rows: list[dict[str, object]] = []
    for row_pos, idx in enumerate(top_t1_order):
        sv_row = sv_alerts[row_pos]
        top3 = np.argsort(-np.abs(sv_row))[:3]
        drivers = "; ".join(f"{feature_names[int(j)]} ({sv_row[int(j)]:+.2f})" for j in top3)
        log_share = float(test_preds.logistics_risk_share[idx])
        rows.append(
            {
                "order_id": str(test_preds.order_ids[idx]),
                "alert_stage": "T1",
                "p_angry_raw": round(float(test_preds.p_t1_raw[idx]), 4),
                "p_severe_late": round(float(test_preds.p_severe_late[idx]), 4),
                "logistics_share_pct": round(log_share * 100.0, 1),
                "quality_share_pct": round((1.0 - log_share) * 100.0, 1),
                "top_3_shap_drivers": drivers,
                "prescribed_ops_action": prescribe_ops_action(True, "T1", log_share),
                "actual_y_angry": int(test_preds.y_true[idx]),
            }
        )

    alerts_df = pd.DataFrame(rows)
    out_alerts_csv.parent.mkdir(parents=True, exist_ok=True)
    alerts_df.to_csv(out_alerts_csv, index=False)
    return alerts_df
