"""Production 2-Stage (T0 -> T1) Early-Warning Cascade with Bootstrap Uncertainty & Calibration.

- Stage 1 (T0, 25 features): 5-bootstrap LightGBM ensemble -> `(p_t0_mean, p_t0_std)`
  so high-uncertainty orders automatically defer to T1.
- Stage 2 (T1, 33 pruned + real-time carrier features):
    50% 3-State Severity Law-of-Total-Probability LGBM (yields logistics vs quality share!)
  + 30% 5-Class Star Rating LGBM (P(1★) + P(2★))
  + 20% 7-Label Comment-Complaint MLP
- Probability calibration: Isotonic calibration fit strictly on Validation (never Test).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline

from src.contracts.feature_glossary import FEATURE_GLOSSARY, Checkpoint
from src.contracts.feature_sets import (
    T0_PRUNED_SPIKE_FEATURES,
    T1_ROUND2_PRUNED_BASE,
    extract_feature_set,
)
from src.evaluation.capacity_elbow import CascadePolicy
from src.features.carrier_congestion import (
    REALTIME_CARRIER_COLS,
    attach_realtime_carrier_to_splits,
)
from src.models.heads import (
    build_5star_labels,
    build_complaint_topic_labels,
    build_mlp_pipeline,
    build_multilabel_matrix,
    build_severity_labels,
    freeze_categories,
    make_5star_lgbm,
    make_binary_lgbm,
    make_severity_multiclass_lgbm,
    make_small_head_lgbm,
    predict_angry_prob,
    prepare_nn_features,
)


@dataclass(frozen=True, slots=True)
class CascadePredictions:
    """All Stage-1 (T0) and Stage-2 (T1) predictions & risk decompositions for a split."""

    order_ids: NDArray[np.str_]
    y_true: NDArray[np.int64]
    y_late: NDArray[np.int64]
    p_t0_raw: NDArray[np.float64]
    p_t0_cal: NDArray[np.float64]
    std_t0: NDArray[np.float64]
    p_t1_raw: NDArray[np.float64]
    p_t1_cal: NDArray[np.float64]
    logistics_risk_share: NDArray[np.float64]
    p_severe_late: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CascadeModelArtifact:
    """Serializable production bundle of all fitted 2-stage cascade heads & calibrators."""

    t0_models: tuple[lgb.LGBMClassifier, ...]
    t0_feature_names: tuple[str, ...]
    t1_severity_model: lgb.LGBMClassifier
    t1_conditional_models: tuple[lgb.LGBMClassifier, lgb.LGBMClassifier, lgb.LGBMClassifier]
    t1_5star_model: lgb.LGBMClassifier
    t1_mlp_pipeline: Pipeline
    t1_shap_model: lgb.LGBMClassifier
    t1_feature_names: tuple[str, ...]
    iso_t0: IsotonicRegression
    iso_t1: IsotonicRegression
    policies: tuple[CascadePolicy, ...] = ()


@dataclass(frozen=True, slots=True)
class TrainedCascadeBundle:
    """Trained models, validation & test predictions, and SHAP-ready T1 frames."""

    val_preds: CascadePredictions
    test_preds: CascadePredictions
    t1_shap_model: lgb.LGBMClassifier
    x_test_t1_lgb: pd.DataFrame
    t1_feature_names: tuple[str, ...]
    artifact: CascadeModelArtifact


def save_cascade_artifact(
    artifact: CascadeModelArtifact,
    policies: tuple[CascadePolicy, ...],
    path: Path,
) -> Path:
    """Attach frozen Val policies and persist the full 2-stage model bundle via joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with_policies = replace(artifact, policies=policies)
    joblib.dump(with_policies, path, compress=3)
    return path


def load_cascade_artifact(path: Path) -> CascadeModelArtifact:
    """Load a persisted `CascadeModelArtifact` bundle from disk and verify its type."""
    loaded = joblib.load(path)
    if not isinstance(loaded, CascadeModelArtifact):
        msg = f"Expected CascadeModelArtifact in {path}, got {type(loaded).__name__}"
        raise TypeError(msg)
    return loaded


def _fit_t0_bootstrap_ensemble(
    x_tr: pd.DataFrame,
    y_tr: NDArray[np.int64],
    x_va: pd.DataFrame,
    x_te: pd.DataFrame,
    cat_cols: list[str],
    n_models: int = 5,
    n_estimators: int = 94,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[lgb.LGBMClassifier, ...],
]:
    """Train 5 bootstrap-resampled T0 LightGBMs -> (mean, std) on Val/Test + fitted models."""
    n = len(x_tr)
    va_preds = np.zeros((n_models, len(x_va)), dtype=np.float64)
    te_preds = np.zeros((n_models, len(x_te)), dtype=np.float64)
    models: list[lgb.LGBMClassifier] = []

    for b in range(n_models):
        rng = np.random.default_rng(100 + b)
        boot_idx = rng.integers(0, n, size=n)
        m = make_binary_lgbm(n_estimators=n_estimators)
        m.set_params(random_state=100 + b)
        m.fit(x_tr.iloc[boot_idx], y_tr[boot_idx], categorical_feature=cat_cols)
        va_preds[b] = np.asarray(m.predict_proba(x_va), dtype=np.float64)[:, 1]
        te_preds[b] = np.asarray(m.predict_proba(x_te), dtype=np.float64)[:, 1]
        models.append(m)

    return (
        va_preds.mean(axis=0),
        va_preds.std(axis=0, ddof=0),
        te_preds.mean(axis=0),
        te_preds.std(axis=0, ddof=0),
        tuple(models),
    )


def train_and_score_cascade(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    staging_dir: Path,
) -> TrainedCascadeBundle:
    """Train full 2-Stage (T0 Bootstrap + T1 50/30/20 Ensemble) strictly on Train, calibrate Val."""
    orders_stg = pd.read_parquet(staging_dir / "orders.parquet")
    reviews_stg = pd.read_parquet(staging_dir / "order_reviews.parquet")

    tr_sc = train_df.loc[train_df["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = val_df.loc[val_df["has_items"].astype(bool)].reset_index(drop=True)
    te_sc = test_df.loc[test_df["has_items"].astype(bool)].reset_index(drop=True)
    tr_c, va_c, te_c = attach_realtime_carrier_to_splits(tr_sc, va_sc, te_sc, staging_dir)

    y_tr_a = tr_c["y_angry"].to_numpy(dtype=np.int64)
    y_va_a = va_c["y_angry"].to_numpy(dtype=np.int64)
    y_te_a = te_c["y_angry"].to_numpy(dtype=np.int64)

    # --- Stage 1: T0 5-Model Bootstrap Ensemble (25 features; exp02 + exp05) ---
    cats_t0 = [c for c in T0_PRUNED_SPIKE_FEATURES if FEATURE_GLOSSARY[c].dtype == "string"]
    x_tr_t0, (x_va_t0, x_te_t0) = freeze_categories(
        extract_feature_set(tr_c, T0_PRUNED_SPIKE_FEATURES, Checkpoint.T0),
        (
            extract_feature_set(va_c, T0_PRUNED_SPIKE_FEATURES, Checkpoint.T0),
            extract_feature_set(te_c, T0_PRUNED_SPIKE_FEATURES, Checkpoint.T0),
        ),
        cats_t0,
    )
    p_va_t0_raw, std_va_t0, p_te_t0_raw, std_te_t0, t0_models = _fit_t0_bootstrap_ensemble(
        x_tr_t0, y_tr_a, x_va_t0, x_te_t0, cats_t0, n_models=5, n_estimators=94
    )

    # --- Stage 2: T1 Winning 50/30/20 Ensemble (33 features; exp08 + exp09 + exp10) ---
    t1_features = (*T1_ROUND2_PRUNED_BASE, *REALTIME_CARRIER_COLS)
    cats_t1 = [c for c in T1_ROUND2_PRUNED_BASE if FEATURE_GLOSSARY[c].dtype == "string"]
    x_tr_t1_raw = pd.concat(
        [
            extract_feature_set(tr_c, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            tr_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_va_t1_raw = pd.concat(
        [
            extract_feature_set(va_c, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            va_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_te_t1_raw = pd.concat(
        [
            extract_feature_set(te_c, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            te_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_tr_t1, (x_va_t1, x_te_t1) = freeze_categories(
        x_tr_t1_raw, (x_va_t1_raw, x_te_t1_raw), cats_t1
    )

    # 2a. 3-State Severity Law of Total Probability (originated & CV-tuned in exp08: 83/106/21/47)
    s_tr = build_severity_labels(tr_c, orders_stg)
    h_sev = make_severity_multiclass_lgbm(83)
    h_sev.fit(x_tr_t1, s_tr, categorical_feature=cats_t1)
    p_va_s = np.asarray(h_sev.predict_proba(x_va_t1), dtype=np.float64)
    p_te_s = np.asarray(h_sev.predict_proba(x_te_t1), dtype=np.float64)

    va_terms: list[NDArray[np.float64]] = []
    te_terms: list[NDArray[np.float64]] = []
    cond_models: list[lgb.LGBMClassifier] = []
    for cls_id, n_est in ((0, 106), (1, 21), (2, 47)):
        m_cls = s_tr == cls_id
        hm = make_small_head_lgbm(n_est) if cls_id == 1 else make_binary_lgbm(n_est)
        hm.fit(x_tr_t1.loc[m_cls], y_tr_a[m_cls], categorical_feature=cats_t1)
        va_terms.append(np.asarray(hm.predict_proba(x_va_t1), dtype=np.float64)[:, 1])
        te_terms.append(np.asarray(hm.predict_proba(x_te_t1), dtype=np.float64)[:, 1])
        cond_models.append(hm)

    va_log_term = p_va_s[:, 1] * va_terms[1] + p_va_s[:, 2] * va_terms[2]
    va_qual_term = p_va_s[:, 0] * va_terms[0]
    p_va_3s = np.clip(va_log_term + va_qual_term, 0.0, 1.0)
    va_log_share = np.where(p_va_3s > 1e-6, va_log_term / np.maximum(p_va_3s, 1e-6), 0.5)

    te_log_term = p_te_s[:, 1] * te_terms[1] + p_te_s[:, 2] * te_terms[2]
    te_qual_term = p_te_s[:, 0] * te_terms[0]
    p_te_3s = np.clip(te_log_term + te_qual_term, 0.0, 1.0)
    te_log_share = np.where(p_te_3s > 1e-6, te_log_term / np.maximum(p_te_3s, 1e-6), 0.5)

    # 2b. 5-Class Star Rating LGBM (originated & CV-tuned in exp10: n_est=69)
    h_5star = make_5star_lgbm(69)
    h_5star.fit(x_tr_t1, build_5star_labels(tr_c), categorical_feature=cats_t1)
    p5_va = np.asarray(h_5star.predict_proba(x_va_t1), dtype=np.float64)
    p5_te = np.asarray(h_5star.predict_proba(x_te_t1), dtype=np.float64)
    p_va_5s = np.clip(p5_va[:, 0] + p5_va[:, 1], 0.0, 1.0)
    p_te_5s = np.clip(p5_te[:, 0] + p5_te[:, 1], 0.0, 1.0)

    # 2c. 7-Label Comment-Complaint MLP (originated in exp09 + exp10)
    y_tr_4 = build_multilabel_matrix(tr_c, orders_stg)
    y_deliv, y_miss, y_qual = build_complaint_topic_labels(tr_c, reviews_stg)
    y_tr_7 = np.column_stack([y_tr_4, y_deliv, y_miss, y_qual])
    x_tr_nn = prepare_nn_features(tr_c)
    x_va_nn = prepare_nn_features(va_c)
    x_te_nn = prepare_nn_features(te_c)
    mlp_pipe = build_mlp_pipeline(x_tr_nn)
    mlp_pipe.fit(x_tr_nn, y_tr_7)
    p_va_mlp = predict_angry_prob(mlp_pipe, x_va_nn, multilabel=True)
    p_te_mlp = predict_angry_prob(mlp_pipe, x_te_nn, multilabel=True)

    # Combine 50/30/20
    p_va_t1_raw = np.clip(0.50 * p_va_3s + 0.30 * p_va_5s + 0.20 * p_va_mlp, 0.0, 1.0)
    p_te_t1_raw = np.clip(0.50 * p_te_3s + 0.30 * p_te_5s + 0.20 * p_te_mlp, 0.0, 1.0)

    # Fit a direct binary T1 surrogate on Train purely for fast exact TreeSHAP explanations
    shap_model = make_binary_lgbm(n_estimators=94)
    shap_model.fit(x_tr_t1, y_tr_a, categorical_feature=cats_t1)

    # Fit Isotonic Calibrators strictly on Validation (never Test!)
    iso_t0 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_va_t0_raw, y_va_a)
    iso_t1 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_va_t1_raw, y_va_a)

    val_preds = CascadePredictions(
        order_ids=va_c["order_id"].astype(str).to_numpy(dtype=str),
        y_true=y_va_a,
        y_late=va_c["y_late"].to_numpy(dtype=np.int64),
        p_t0_raw=p_va_t0_raw,
        p_t0_cal=np.asarray(iso_t0.predict(p_va_t0_raw), dtype=np.float64),
        std_t0=std_va_t0,
        p_t1_raw=p_va_t1_raw,
        p_t1_cal=np.asarray(iso_t1.predict(p_va_t1_raw), dtype=np.float64),
        logistics_risk_share=va_log_share,
        p_severe_late=p_va_s[:, 2],
    )
    test_preds = CascadePredictions(
        order_ids=te_c["order_id"].astype(str).to_numpy(dtype=str),
        y_true=y_te_a,
        y_late=te_c["y_late"].to_numpy(dtype=np.int64),
        p_t0_raw=p_te_t0_raw,
        p_t0_cal=np.asarray(iso_t0.predict(p_te_t0_raw), dtype=np.float64),
        std_t0=std_te_t0,
        p_t1_raw=p_te_t1_raw,
        p_t1_cal=np.asarray(iso_t1.predict(p_te_t1_raw), dtype=np.float64),
        logistics_risk_share=te_log_share,
        p_severe_late=p_te_s[:, 2],
    )
    artifact = CascadeModelArtifact(
        t0_models=t0_models,
        t0_feature_names=T0_PRUNED_SPIKE_FEATURES,
        t1_severity_model=h_sev,
        t1_conditional_models=(cond_models[0], cond_models[1], cond_models[2]),
        t1_5star_model=h_5star,
        t1_mlp_pipeline=mlp_pipe,
        t1_shap_model=shap_model,
        t1_feature_names=t1_features,
        iso_t0=iso_t0,
        iso_t1=iso_t1,
    )
    return TrainedCascadeBundle(
        val_preds=val_preds,
        test_preds=test_preds,
        t1_shap_model=shap_model,
        x_test_t1_lgb=x_te_t1,
        t1_feature_names=t1_features,
        artifact=artifact,
    )
