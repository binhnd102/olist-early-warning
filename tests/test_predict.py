"""TDD tests verifying the 3-output inference contract (p_angry, reason/SHAP, Ops action)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.evaluation.capacity_elbow import CascadePolicy
from src.models.cascade import CascadePredictions
from src.models.predict import (
    build_order_predictions,
    predictions_to_dataframe,
    select_archetype_showcase_indices,
)


def test_build_order_predictions_returns_all_three_inference_outputs_across_archetypes() -> None:
    rng = np.random.default_rng(0)
    x_df = pd.DataFrame(
        {
            "dispatch_pct_of_eta": rng.uniform(0.05, 0.8, size=40),
            "n_items": rng.integers(1, 5, size=40).astype("int64"),
        }
    )
    y_train = (x_df["dispatch_pct_of_eta"] > 0.45).astype(np.int64).to_numpy()
    model = lgb.LGBMClassifier(n_estimators=10, num_leaves=7, verbose=-1, random_state=42)
    model.fit(x_df, y_train)

    preds = CascadePredictions(
        order_ids=np.array(["o_t0", "o_log", "o_qual", "o_ok"], dtype=str),
        y_true=np.array([1, 1, 1, 0], dtype=np.int64),
        y_late=np.array([1, 1, 0, 0], dtype=np.int64),
        p_t0_raw=np.array([0.75, 0.20, 0.20, 0.05]),
        p_t0_cal=np.array([0.75, 0.20, 0.20, 0.05]),
        std_t0=np.array([0.02, 0.03, 0.03, 0.02]),
        p_t1_raw=np.array([0.70, 0.65, 0.40, 0.06]),
        p_t1_cal=np.array([0.70, 0.65, 0.40, 0.06]),
        logistics_risk_share=np.array([0.80, 0.85, 0.25, 0.40]),
        p_severe_late=np.array([0.70, 0.80, 0.08, 0.02]),
    )
    policy = CascadePolicy(
        tier_name="Recommended",
        k_frac=0.10,
        t0_precision_floor=0.45,
        tau_high_lcb=0.50,
        p_star_t1=0.30,
        k_t0_frac=0.03,
        k_t1_frac=0.07,
    )

    idx, labels = select_archetype_showcase_indices(preds, policy, per_group=1)
    records = build_order_predictions(
        indices=idx,
        archetype_labels=labels,
        preds=preds,
        policy=policy,
        shap_model=model,
        x_t1=x_df.iloc[:4],
        feature_names=("dispatch_pct_of_eta", "n_items"),
    )
    df = predictions_to_dataframe(records)
    assert len(df) == 4
    assert list(df["alert_stage"]) == ["T0", "T1", "T1", "NONE"]
    assert list(df["risk_tier"]) == ["CRITICAL", "CRITICAL", "HIGH_WATCH", "NORMAL"]
    assert "carrier" in str(df.loc[1, "prescribed_ops_action"]).lower()
    assert "quality" in str(df.loc[2, "prescribed_ops_action"]).lower()
    assert "no action" in str(df.loc[3, "prescribed_ops_action"]).lower()
    assert all(len(str(s)) > 5 for s in df["top_3_shap_drivers"])
