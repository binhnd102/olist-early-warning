"""Experiment 09: Multi-Label Neural Network (MLP) on Pruned 33 Features.

Trains a shared-trunk tabular MLP (`128 -> 64`, ReLU, Adam, L2 weight decay, Quantile-Normal
scaling fit strictly on Train) simultaneously on 4 binary labels:
  [y_angry, y_late, y_severe_late, y_on_time_angry]

Compares via 5-fold expanding-window Train `TimeSeriesSplit` -> untouched Val & Test:
  - A. Single-Label MLP (y_angry only — ablation baseline)
  - B. Multi-Label MLP (4 joint targets -> y_angry head)
  - C. Tree + NN Diversity Blend (80% exp08 LGBM Direct+3State + 20% Multi-Label MLP)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from experiments.exp02_lgbm_t0_t1.run import _format_row
from experiments.exp06_realtime_carrier_signals.run import _run_cv_and_refit
from experiments.exp08_severity_3state_decomp.run import (
    _build_severity_labels,
    _run_3state_total_prob,
)
from src.contracts.feature_glossary import FEATURE_GLOSSARY, Checkpoint
from src.contracts.feature_sets import T1_ROUND2_PRUNED_BASE, extract_feature_set
from src.data.splits import load_chronological_splits
from src.evaluation.metrics import (
    ExperimentResult,
    SplitMetrics,
    evaluate_predictions,
    get_git_sha,
)
from src.evaluation.temporal_cv import CVSummary, iter_temporal_folds, summarize_cv_folds
from src.features.carrier_congestion import (
    REALTIME_CARRIER_COLS,
    attach_realtime_carrier_to_splits,
)

MULTILABEL_TARGETS: tuple[str, ...] = (
    "y_angry",
    "y_late",
    "y_severe_late",
    "y_on_time_angry",
)


def _build_multilabel_matrix(
    df: pd.DataFrame,
    orders_stg: pd.DataFrame,
) -> NDArray[np.int64]:
    """Build (N, 4) binary target matrix: [y_angry, y_late, y_severe_late, y_on_time_angry]."""
    y_angry = df["y_angry"].to_numpy(dtype=np.int64)
    y_late = df["y_late"].to_numpy(dtype=np.int64)
    sev = _build_severity_labels(df, orders_stg)
    y_severe = (sev == 2).astype(np.int64)
    y_on_time_angry = ((y_angry == 1) & (y_late == 0)).astype(np.int64)
    return np.column_stack([y_angry, y_late, y_severe, y_on_time_angry])


def _prepare_nn_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract pruned 28 mart features + 5 real-time carrier signals, casting bool -> float64."""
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


def _build_mlp_pipeline(x_sample: pd.DataFrame, max_iter: int = 35) -> Pipeline:
    """Build Quantile-Normal tabular preprocessor + regularized 2-layer MLP."""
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


def _predict_angry_prob(
    pipe: Pipeline,
    x_df: pd.DataFrame,
    multilabel: bool,
) -> NDArray[np.float64]:
    probs = np.asarray(pipe.predict_proba(x_df), dtype=np.float64)
    # Multi-label MLPClassifier returns shape (N, n_labels) with col 0 = y_angry;
    # Single-label returns shape (N, 2) with col 1 = P(y_angry = 1).
    return probs[:, 0] if multilabel else probs[:, 1]


def _run_mlp_cv_and_refit(
    tr_df: pd.DataFrame,
    x_tr: pd.DataFrame,
    y_tr_target: NDArray[np.int64],
    y_tr_angry: NDArray[np.int64],
    x_va: pd.DataFrame,
    y_va_angry: NDArray[np.int64],
    x_te: pd.DataFrame,
    y_te_angry: NDArray[np.int64],
    multilabel: bool,
    n_splits: int = 5,
) -> tuple[CVSummary, SplitMetrics, SplitMetrics, NDArray[np.float64], NDArray[np.float64]]:
    """Run 5-fold Train TimeSeriesSplit CV for MLP, then refit on full Train."""
    fold_metrics: list[SplitMetrics] = []
    for tr_idx, va_idx in iter_temporal_folds(tr_df, n_splits=n_splits):
        pipe = _build_mlp_pipeline(x_tr)
        pipe.fit(x_tr.iloc[tr_idx], y_tr_target[tr_idx])
        p_va_fold = _predict_angry_prob(pipe, x_tr.iloc[va_idx], multilabel=multilabel)
        fold_metrics.append(evaluate_predictions(y_tr_angry[va_idx], p_va_fold))

    cv_summary = summarize_cv_folds(fold_metrics)

    final_pipe = _build_mlp_pipeline(x_tr)
    final_pipe.fit(x_tr, y_tr_target)
    p_va = _predict_angry_prob(final_pipe, x_va, multilabel=multilabel)
    p_te = _predict_angry_prob(final_pipe, x_te, multilabel=multilabel)
    return (
        cv_summary,
        evaluate_predictions(y_va_angry, p_va),
        evaluate_predictions(y_te_angry, p_te),
        p_va,
        p_te,
    )


def main(argv: list[str] | None = None) -> None:
    """Run exp09 benchmarking Single-Label MLP, Multi-Label MLP, and LGBM+MLP blend."""
    parser = argparse.ArgumentParser(description="Exp09: Multi-Label Neural Network (MLP).")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp09_mlp_multilabel"))
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    orders_stg = pd.read_parquet(args.staging_dir / "orders.parquet")
    sha = get_git_sha()

    tr_sc = splits.train.loc[splits.train["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = splits.val.loc[splits.val["has_items"].astype(bool)].reset_index(drop=True)
    te_sc = splits.test.loc[splits.test["has_items"].astype(bool)].reset_index(drop=True)
    tr_c, va_c, te_c = attach_realtime_carrier_to_splits(tr_sc, va_sc, te_sc, args.staging_dir)

    x_tr_nn = _prepare_nn_features(tr_c)
    x_va_nn = _prepare_nn_features(va_c)
    x_te_nn = _prepare_nn_features(te_c)

    y_tr_multi = _build_multilabel_matrix(tr_c, orders_stg)
    y_tr_angry = tr_c["y_angry"].to_numpy(dtype=np.int64)
    y_va_angry = va_c["y_angry"].to_numpy(dtype=np.int64)
    y_te_angry = te_c["y_angry"].to_numpy(dtype=np.int64)

    # A. Single-Label MLP (ablation)
    cv_single, val_single, test_single, _, _ = _run_mlp_cv_and_refit(
        tr_c,
        x_tr_nn,
        y_tr_angry,
        y_tr_angry,
        x_va_nn,
        y_va_angry,
        x_te_nn,
        y_te_angry,
        multilabel=False,
        n_splits=args.n_splits,
    )

    # B. Multi-Label MLP (4 joint targets: y_angry, y_late, y_severe_late, y_on_time_angry)
    cv_multi, val_multi, test_multi, p_va_mlp, p_te_mlp = _run_mlp_cv_and_refit(
        tr_c,
        x_tr_nn,
        y_tr_multi,
        y_tr_angry,
        x_va_nn,
        y_va_angry,
        x_te_nn,
        y_te_angry,
        multilabel=True,
        n_splits=args.n_splits,
    )

    # C. Tree + NN Diversity Blend (80% exp08 LGBM Direct+3State + 20% Multi-Label MLP)
    cat_cols = [c for c in T1_ROUND2_PRUNED_BASE if FEATURE_GLOSSARY[c].dtype == "string"]
    x_tr_lgb = pd.concat(
        [
            extract_feature_set(tr_c, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            tr_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_va_lgb = pd.concat(
        [
            extract_feature_set(va_c, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            va_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_te_lgb = pd.concat(
        [
            extract_feature_set(te_c, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            te_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    s_tr = _build_severity_labels(tr_c, orders_stg)
    _, _, _, _, _, p_va_dir, p_te_dir = _run_cv_and_refit(
        tr_c, x_tr_lgb, y_tr_angry, x_va_lgb, y_va_angry, x_te_lgb, y_te_angry, cat_cols, False, 5
    )
    _, _, _, p_va_3s, p_te_3s, _ = _run_3state_total_prob(
        tr_c, x_tr_lgb, y_tr_angry, s_tr, x_va_lgb, y_va_angry, x_te_lgb, y_te_angry, cat_cols, 5
    )
    p_va_lgbm = 0.5 * p_va_dir + 0.5 * p_va_3s
    p_te_lgbm = 0.5 * p_te_dir + 0.5 * p_te_3s

    val_blend = evaluate_predictions(y_va_angry, 0.80 * p_va_lgbm + 0.20 * p_va_mlp)
    test_blend = evaluate_predictions(y_te_angry, 0.80 * p_te_lgbm + 0.20 * p_te_mlp)
    elapsed = time.perf_counter() - t0_clock

    features = (*T1_ROUND2_PRUNED_BASE, *REALTIME_CARRIER_COLS)
    result: ExperimentResult = {
        "experiment": "exp09_mlp_multilabel_t1",
        "model_family": "MLPClassifier(128,64, multi-label=4, QuantileNormal)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(features),
        "features": list(features),
        "git_sha": sha,
        "train_cv": cv_multi,
        "val": val_multi,
        "test": test_multi,
        "notes": (
            f"Labels={list(MULTILABEL_TARGETS)} | "
            f"Single-Label MLP Val ROC={val_single['roc_auc']:.4f} | "
            f"80/20 Blend Val ROC={val_blend['roc_auc']:.4f}, PR={val_blend['pr_auc']:.4f} | "
            f"Test ROC={test_blend['roc_auc']:.4f}, PR={test_blend['pr_auc']:.4f}"
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")

    print(f"[exp09] Multi-Label MLP finished in {elapsed:.2f}s")
    print(
        f"  Train 5-fold CV Single-Label MLP : ROC={cv_single['roc_auc_mean']:.4f} "
        f"(+/- {cv_single['roc_auc_std']:.4f}) | PR={cv_single['pr_auc_mean']:.4f}"
    )
    print(
        f"  Train 5-fold CV Multi-Label MLP  : ROC={cv_multi['roc_auc_mean']:.4f} "
        f"(+/- {cv_multi['roc_auc_std']:.4f}) | PR={cv_multi['pr_auc_mean']:.4f}"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, untouched) ---")
    print(_format_row("A. Single-Label MLP", val_single))
    print(_format_row("B. Multi-Label MLP", val_multi))
    print(_format_row("C. 80/20 LGBM+MLP", val_blend))
    print("\n--- HOLDOUT TEST (May-Oct 2018, untouched) ---")
    print(_format_row("A. Single-Label MLP", test_single))
    print(_format_row("B. Multi-Label MLP", test_multi))
    print(_format_row("C. 80/20 LGBM+MLP", test_blend))


if __name__ == "__main__":
    main()
