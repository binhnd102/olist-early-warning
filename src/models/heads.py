"""Production model heads, preprocessors, and training-only auxiliary label builders.

All modeling components used by the final 2-stage (T0 -> T1) cascade live here inside `src/`
so production code has zero dependency on `experiments/`. Each component documents the
chronological experiment in `experiments/` where it was originally designed and validated:

- `freeze_categories`, `make_binary_lgbm`:
    Originated & validated in `experiments/exp02_lgbm_t0_t1`.
- `build_severity_labels`, `make_severity_multiclass_lgbm`, `make_small_head_lgbm`:
    Originated & validated in `experiments/exp08_severity_3state_decomp`.
- `build_multilabel_matrix`, `prepare_nn_features`, `build_mlp_pipeline`, `predict_angry_prob`:
    Originated & validated in `experiments/exp09_mlp_multilabel`.
- `build_5star_labels`, `make_5star_lgbm`, `build_complaint_topic_labels`:
    Originated & validated in `experiments/exp10_star_and_complaint_heads`.
"""

from __future__ import annotations

import re
import unicodedata

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from src.contracts.feature_glossary import FEATURE_GLOSSARY, Checkpoint
from src.contracts.feature_sets import T1_ROUND2_PRUNED_BASE, extract_feature_set
from src.features.carrier_congestion import REALTIME_CARRIER_COLS

# Training-only Portuguese complaint-topic regexes (validated in exp10_star_and_complaint_heads).
RE_DELIVERY = re.compile(r"atras|demor|nao cheg|correio|entrega|prazo|nunca cheg|extrav")
RE_MISSING_WRONG = re.compile(
    r"falt|errad|diferent|incomplet|veio so|so veio|outro produto|nao veio|trocad"
)
RE_QUALITY_DEFECT = re.compile(
    r"quebr|defeit|pessim|ruim|horrivel|estrag|danific|frac[oa]|fals|lixo|nao funciona"
)


# ---------------------------------------------------------------------------
# Base LightGBM & Categorical Vocabulary Freezing (exp02_lgbm_t0_t1)
# ---------------------------------------------------------------------------


def freeze_categories(
    fit_df: pd.DataFrame,
    other_dfs: tuple[pd.DataFrame, ...],
    cat_cols: list[str],
) -> tuple[pd.DataFrame, tuple[pd.DataFrame, ...]]:
    """Freeze categorical vocabularies on `fit_df` ONLY (unseen values map to NaN).

    Originated & validated in `experiments/exp02_lgbm_t0_t1`.
    """
    fit_out = fit_df.copy()
    others_out = tuple(df.copy() for df in other_dfs)
    for col in cat_cols:
        cats = pd.Index(sorted(fit_out[col].astype(str).unique()))
        cat_type = pd.CategoricalDtype(categories=cats)
        fit_out[col] = fit_out[col].astype(str).astype(cat_type)
        for frame in others_out:
            vals = frame[col].astype(str)
            frame[col] = vals.where(vals.isin(cats)).astype(cat_type)
    return fit_out, others_out


def make_binary_lgbm(n_estimators: int = 1000) -> lgb.LGBMClassifier:
    """Regularized binary LightGBM head.

    Originated & validated in `experiments/exp02_lgbm_t0_t1`.
    """
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


# ---------------------------------------------------------------------------
# 3-State Delivery Severity Decomposition (exp08_severity_3state_decomp)
# ---------------------------------------------------------------------------


def build_severity_labels(
    df: pd.DataFrame,
    orders_stg: pd.DataFrame,
) -> NDArray[np.int64]:
    """Compute training-only 3-class delivery severity label:
    0 = On-Time (delay <= 0d, delivered),
    1 = Mild Late (0 < delay <= 5d),
    2 = Severe Late (delay > 5d) or Undelivered.

    Originated & validated in `experiments/exp08_severity_3state_decomp`.
    """
    m = df[["order_id", "is_undelivered"]].merge(
        orders_stg[["order_id", "order_delivered_customer_date", "order_estimated_delivery_date"]],
        on="order_id",
        how="left",
        validate="1:1",
    )
    delay_days = (
        (m["order_delivered_customer_date"] - m["order_estimated_delivery_date"])
        .dt.total_seconds()
        .to_numpy(dtype=np.float64)
        / 86400.0
    )
    undeliv = m["is_undelivered"].to_numpy(dtype=bool)
    sev = np.zeros(len(m), dtype=np.int64)
    sev[(delay_days > 0.0) & (delay_days <= 5.0) & (~undeliv)] = 1
    sev[(delay_days > 5.0) | undeliv] = 2
    return sev


def make_severity_multiclass_lgbm(n_estimators: int) -> lgb.LGBMClassifier:
    """3-class delivery severity LightGBM head predicting P(OnTime), P(MildLate), P(SevereLate).

    Originated & validated in `experiments/exp08_severity_3state_decomp`.
    """
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def make_small_head_lgbm(n_estimators: int) -> lgb.LGBMClassifier:
    """More strongly regularized binary LightGBM for smaller conditional strata (e.g. S=1).

    Originated & validated in `experiments/exp08_severity_3state_decomp`.
    """
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=3.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


# ---------------------------------------------------------------------------
# Multi-Label Tabular MLP Head (exp09_mlp_multilabel)
# ---------------------------------------------------------------------------


def build_multilabel_matrix(
    df: pd.DataFrame,
    orders_stg: pd.DataFrame,
) -> NDArray[np.int64]:
    """Build (N, 4) training-only target matrix:
    [y_angry, y_late, y_severe_late, y_on_time_angry].

    Originated & validated in `experiments/exp09_mlp_multilabel`.
    """
    y_angry = df["y_angry"].to_numpy(dtype=np.int64)
    y_late = df["y_late"].to_numpy(dtype=np.int64)
    sev = build_severity_labels(df, orders_stg)
    y_severe = (sev == 2).astype(np.int64)
    y_on_time_angry = ((y_angry == 1) & (y_late == 0)).astype(np.int64)
    return np.column_stack([y_angry, y_late, y_severe, y_on_time_angry])


def prepare_nn_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract pruned 28 mart features + 5 real-time carrier signals, casting bool -> float64.

    Originated & validated in `experiments/exp09_mlp_multilabel`.
    """
    x_df = pd.concat(
        [
            extract_feature_set(df, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            df[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    for col in T1_ROUND2_PRUNED_BASE:
        if FEATURE_GLOSSARY[col].dtype == "bool":
            x_df[col] = x_df[col].astype("float64")
    return x_df


def build_mlp_pipeline(x_sample: pd.DataFrame, max_iter: int = 35) -> Pipeline:
    """Build Quantile-Normal tabular preprocessor + regularized 2-layer MLP (128 -> 64).

    Originated & validated in `experiments/exp09_mlp_multilabel`.
    """
    cat_cols = [c for c in T1_ROUND2_PRUNED_BASE if FEATURE_GLOSSARY[c].dtype == "string"]
    bool_cols = [c for c in T1_ROUND2_PRUNED_BASE if FEATURE_GLOSSARY[c].dtype == "bool"]
    num_cols = [c for c in x_sample.columns if c not in cat_cols and c not in bool_cols]

    num_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            (
                "quantile",
                QuantileTransformer(
                    n_quantiles=500,
                    output_distribution="normal",
                    subsample=20_000,
                    random_state=42,
                ),
            ),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=25,
                    sparse_output=False,
                ),
            ),
        ]
    )

    prep = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("bool", "passthrough", bool_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.05,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=6,
        random_state=42,
    )
    return Pipeline(steps=[("prep", prep), ("mlp", mlp)])


def predict_angry_prob(
    pipe: Pipeline,
    x_df: pd.DataFrame,
    multilabel: bool,
) -> NDArray[np.float64]:
    """Extract P(y_angry = 1) from either a multi-label or binary sklearn MLP pipeline.

    Originated & validated in `experiments/exp09_mlp_multilabel`.
    """
    probs = np.asarray(pipe.predict_proba(x_df), dtype=np.float64)
    return probs[:, 0] if multilabel else probs[:, 1]


# ---------------------------------------------------------------------------
# 5-Star Ordinal Head & Complaint-Topic Labels (exp10_star_and_complaint_heads)
# ---------------------------------------------------------------------------


def _strip_accents_lower(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def build_complaint_topic_labels(
    df: pd.DataFrame,
    reviews_stg: pd.DataFrame,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Training-only weak labels from Portuguese review comments for complaint root causes:
    (y_cmp_delivery, y_cmp_missing_wrong, y_cmp_quality_defect).

    Originated & validated in `experiments/exp10_star_and_complaint_heads`.
    """
    rev = reviews_stg[["order_id", "review_comment_title", "review_comment_message"]].copy()
    rev["full_text"] = (
        rev["review_comment_title"].fillna("").astype(str)
        + " "
        + rev["review_comment_message"].fillna("").astype(str)
    )
    agg_txt = rev.groupby("order_id", as_index=False)["full_text"].agg(" ".join)
    merged = df[["order_id", "y_angry"]].merge(agg_txt, on="order_id", how="left", validate="1:1")
    clean = merged["full_text"].fillna("").astype(str).map(_strip_accents_lower)
    is_angry = merged["y_angry"].to_numpy(dtype=np.int64) == 1

    y_deliv = (clean.str.contains(RE_DELIVERY, regex=True).to_numpy() & is_angry).astype(np.int64)
    y_miss = (clean.str.contains(RE_MISSING_WRONG, regex=True).to_numpy() & is_angry).astype(
        np.int64
    )
    y_qual = (clean.str.contains(RE_QUALITY_DEFECT, regex=True).to_numpy() & is_angry).astype(
        np.int64
    )
    return y_deliv, y_miss, y_qual


def build_5star_labels(df: pd.DataFrame) -> NDArray[np.int64]:
    """Map min_review_score (1..5) to 0..4; unreviewed angry/canceled orders map to 0 (1★).

    Originated & validated in `experiments/exp10_star_and_complaint_heads`.
    """
    scores = df["min_review_score"].to_numpy(dtype=np.float64)
    y_angry = df["y_angry"].to_numpy(dtype=np.int64)
    cls = np.where(np.isnan(scores), np.where(y_angry == 1, 0, 4), np.clip(scores - 1.0, 0.0, 4.0))
    return cls.astype(np.int64)


def make_5star_lgbm(n_estimators: int) -> lgb.LGBMClassifier:
    """5-class star rating LightGBM head; angry probability is P(1★) + P(2★).

    Originated & validated in `experiments/exp10_star_and_complaint_heads`.
    """
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=5,
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
