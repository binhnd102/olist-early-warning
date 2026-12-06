"""Round-trip persistence tests for the serialized 2-stage cascade model bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.capacity_elbow import CascadePolicy
from src.models.cascade import (
    CascadeModelArtifact,
    load_cascade_artifact,
    save_cascade_artifact,
)
from src.models.heads import make_5star_lgbm, make_binary_lgbm, make_severity_multiclass_lgbm


def test_cascade_artifact_save_and_load_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(120, 4))
    y_bin = (x[:, 0] + rng.normal(scale=0.5, size=120) > 0).astype(np.int64)
    y_3 = np.clip((x[:, 0] + 1.5).astype(np.int64), 0, 2)
    y_5 = np.clip((x[:, 0] + 2.5).astype(np.int64), 0, 4)

    m_bin = make_binary_lgbm(n_estimators=5).fit(x, y_bin)
    m_3 = make_severity_multiclass_lgbm(n_estimators=5).fit(x, y_3)
    m_5 = make_5star_lgbm(n_estimators=5).fit(x, y_5)
    pipe = Pipeline(steps=[("scale", StandardScaler())]).fit(x)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
        np.linspace(0.0, 1.0, 20), np.linspace(0.0, 1.0, 20)
    )

    pol = CascadePolicy(
        tier_name="Recommended Elbow (Top 10%)",
        k_frac=0.10,
        t0_precision_floor=0.45,
        tau_high_lcb=0.35,
        p_star_t1=0.25,
        k_t0_frac=0.03,
        k_t1_frac=0.07,
    )
    art = CascadeModelArtifact(
        t0_models=(m_bin,),
        t0_feature_names=("f0", "f1", "f2", "f3"),
        t1_severity_model=m_3,
        t1_conditional_models=(m_bin, m_bin, m_bin),
        t1_5star_model=m_5,
        t1_mlp_pipeline=pipe,
        t1_shap_model=m_bin,
        t1_feature_names=("f0", "f1", "f2", "f3"),
        iso_t0=iso,
        iso_t1=iso,
    )

    out_file = save_cascade_artifact(
        art,
        policies=(pol,),
        path=tmp_path / "models" / "bundle.joblib",
    )
    assert out_file.is_file()

    loaded = load_cascade_artifact(out_file)
    assert len(loaded.policies) == 1
    assert loaded.policies[0].p_star_t1 == pytest.approx(0.25)
    np.testing.assert_allclose(
        loaded.t0_models[0].predict_proba(x),
        m_bin.predict_proba(x),
    )
