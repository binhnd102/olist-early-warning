"""Experiment 07: Pruned 33-feature T1 + Law of Total Probability Decomposition.

Compares on 5-fold expanding-window Train `TimeSeriesSplit` -> untouched Val & Test:
  - A. Direct P(y_angry | X) on pruned 33 features (check 37 -> 33 prune)
  - B. Logistics-only product: P(y_angry | y_late=1, X) * P(y_late=1 | X)
  - C. Full Law of Total Probability:
         P(angry|late, X)*P(late|X) + P(angry|ontime, X)*(1 - P(late|X))
  - D. 50/50 Ensemble of Direct (A) + Law of Total Probability (C)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from experiments.exp02_lgbm_t0_t1.run import _format_row, _freeze_categories
from experiments.exp06_realtime_carrier_signals.run import _make_lgbm, _run_cv_and_refit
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


def _fit_conditional_head(
    x_tr: pd.DataFrame,
    y_tr: NDArray[np.int64],
    x_va: pd.DataFrame,
    y_va: NDArray[np.int64],
    cat_cols: list[str],
) -> tuple[lgb.LGBMClassifier, int]:
    """Fit a conditional LightGBM head with early stopping on fold validation slice."""
    m = _make_lgbm(n_estimators=1000, tuned=False)
    m.fit(
        x_tr,
        y_tr,
        eval_X=x_va,
        eval_y=y_va,
        eval_metric="binary_logloss",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    return m, max(25, int(m.best_iteration_ or 100))


def _run_total_prob_pipeline(
    tr_df: pd.DataFrame,
    x_tr: pd.DataFrame,
    y_tr_angry: NDArray[np.int64],
    y_tr_late: NDArray[np.int64],
    x_va: pd.DataFrame,
    y_va_angry: NDArray[np.int64],
    x_te: pd.DataFrame,
    y_te_angry: NDArray[np.int64],
    cat_cols: list[str],
    n_splits: int = 5,
) -> tuple[
    CVSummary,
    SplitMetrics,
    SplitMetrics,
    SplitMetrics,
    SplitMetrics,
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[int, int, int],
]:
    """Train 3 heads via 5-fold Train CV, refit full Train, and combine via Total Probability."""
    cv_total_folds: list[SplitMetrics] = []
    iters_late: list[int] = []
    iters_a_late: list[int] = []
    iters_a_on: list[int] = []

    for tr_idx, va_idx in iter_temporal_folds(tr_df, n_splits=n_splits):
        x_f_tr, (x_f_va,) = _freeze_categories(x_tr.iloc[tr_idx], (x_tr.iloc[va_idx],), cat_cols)
        yl_tr, yl_va = y_tr_late[tr_idx], y_tr_late[va_idx]
        ya_tr, ya_va = y_tr_angry[tr_idx], y_tr_angry[va_idx]

        # Head 1: P(y_late = 1 | X)
        m_late, it1 = _fit_conditional_head(x_f_tr, yl_tr, x_f_va, yl_va, cat_cols)
        iters_late.append(it1)
        p_late = np.asarray(m_late.predict_proba(x_f_va), dtype=np.float64)[:, 1]

        # Head 2: P(y_angry = 1 | y_late = 1, X)
        tr_l1 = yl_tr == 1
        va_l1 = yl_va == 1
        m_al, it2 = _fit_conditional_head(
            x_f_tr.loc[tr_l1], ya_tr[tr_l1], x_f_va.loc[va_l1], ya_va[va_l1], cat_cols
        )
        iters_a_late.append(it2)
        p_a_given_late = np.asarray(m_al.predict_proba(x_f_va), dtype=np.float64)[:, 1]

        # Head 3: P(y_angry = 1 | y_late = 0, X)
        tr_l0 = yl_tr == 0
        va_l0 = yl_va == 0
        m_ao, it3 = _fit_conditional_head(
            x_f_tr.loc[tr_l0], ya_tr[tr_l0], x_f_va.loc[va_l0], ya_va[va_l0], cat_cols
        )
        iters_a_on.append(it3)
        p_a_given_on = np.asarray(m_ao.predict_proba(x_f_va), dtype=np.float64)[:, 1]

        p_total = np.clip(p_a_given_late * p_late + p_a_given_on * (1.0 - p_late), 0.0, 1.0)
        cv_total_folds.append(evaluate_predictions(ya_va, p_total))

    cv_summary = summarize_cv_folds(cv_total_folds)
    n1 = int(round(float(np.median(iters_late))))
    n2 = int(round(float(np.median(iters_a_late))))
    n3 = int(round(float(np.median(iters_a_on))))

    # Refit all 3 heads on full Train (Val & Test 100% untouched!)
    x_tr_f, (x_va_f, x_te_f) = _freeze_categories(x_tr, (x_va, x_te), cat_cols)

    h_late = _make_lgbm(n_estimators=n1, tuned=False)
    h_late.fit(x_tr_f, y_tr_late, categorical_feature=cat_cols)

    mask_l1 = y_tr_late == 1
    h_a_late = _make_lgbm(n_estimators=n2, tuned=False)
    h_a_late.fit(x_tr_f.loc[mask_l1], y_tr_angry[mask_l1], categorical_feature=cat_cols)

    mask_l0 = y_tr_late == 0
    h_a_on = _make_lgbm(n_estimators=n3, tuned=False)
    h_a_on.fit(x_tr_f.loc[mask_l0], y_tr_angry[mask_l0], categorical_feature=cat_cols)

    # Evaluate Val
    p_va_late = np.asarray(h_late.predict_proba(x_va_f), dtype=np.float64)[:, 1]
    p_va_al = np.asarray(h_a_late.predict_proba(x_va_f), dtype=np.float64)[:, 1]
    p_va_ao = np.asarray(h_a_on.predict_proba(x_va_f), dtype=np.float64)[:, 1]
    p_va_prod = np.clip(p_va_al * p_va_late, 0.0, 1.0)
    p_va_tot = np.clip(p_va_prod + p_va_ao * (1.0 - p_va_late), 0.0, 1.0)

    # Evaluate Test
    p_te_late = np.asarray(h_late.predict_proba(x_te_f), dtype=np.float64)[:, 1]
    p_te_al = np.asarray(h_a_late.predict_proba(x_te_f), dtype=np.float64)[:, 1]
    p_te_ao = np.asarray(h_a_on.predict_proba(x_te_f), dtype=np.float64)[:, 1]
    p_te_prod = np.clip(p_te_al * p_te_late, 0.0, 1.0)
    p_te_tot = np.clip(p_te_prod + p_te_ao * (1.0 - p_te_late), 0.0, 1.0)

    return (
        cv_summary,
        evaluate_predictions(y_va_angry, p_va_prod),
        evaluate_predictions(y_te_angry, p_te_prod),
        evaluate_predictions(y_va_angry, p_va_tot),
        evaluate_predictions(y_te_angry, p_te_tot),
        p_va_tot,
        p_te_tot,
        (n1, n2, n3),
    )


def main(argv: list[str] | None = None) -> None:
    """Run exp07 comparing pruned direct LGBM vs Law of Total Probability decomposition."""
    parser = argparse.ArgumentParser(description="Exp07: Pruned 33 + Law of Total Probability.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp07_total_probability_decomp"),
    )
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    sha = get_git_sha()

    tr_sc = splits.train.loc[splits.train["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = splits.val.loc[splits.val["has_items"].astype(bool)].reset_index(drop=True)
    te_sc = splits.test.loc[splits.test["has_items"].astype(bool)].reset_index(drop=True)
    tr_c, va_c, te_c = attach_realtime_carrier_to_splits(tr_sc, va_sc, te_sc, args.staging_dir)

    features = (*T1_ROUND2_PRUNED_BASE, *REALTIME_CARRIER_COLS)
    cat_cols = [c for c in T1_ROUND2_PRUNED_BASE if FEATURE_GLOSSARY[c].dtype == "string"]

    x_tr = pd.concat(
        [
            extract_feature_set(tr_c, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            tr_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_va = pd.concat(
        [
            extract_feature_set(va_c, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            va_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_te = pd.concat(
        [
            extract_feature_set(te_c, T1_ROUND2_PRUNED_BASE, Checkpoint.T1),
            te_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )

    y_tr_a = tr_c["y_angry"].to_numpy(dtype=np.int64)
    y_va_a = va_c["y_angry"].to_numpy(dtype=np.int64)
    y_te_a = te_c["y_angry"].to_numpy(dtype=np.int64)
    y_tr_l = tr_c["y_late"].to_numpy(dtype=np.int64)

    # A. Direct P(y_angry | X) on pruned 33 features
    _, it_dir, cv_dir, val_dir, test_dir, p_va_dir, p_te_dir = _run_cv_and_refit(
        tr_c, x_tr, y_tr_a, x_va, y_va_a, x_te, y_te_a, cat_cols, False, args.n_splits
    )

    # B & C. Law of Total Probability (3 heads)
    (
        cv_tot,
        val_prod,
        test_prod,
        val_tot,
        test_tot,
        p_va_tot,
        p_te_tot,
        (n1, n2, n3),
    ) = _run_total_prob_pipeline(
        tr_c, x_tr, y_tr_a, y_tr_l, x_va, y_va_a, x_te, y_te_a, cat_cols, args.n_splits
    )

    # D. 50/50 Ensemble of Direct + Law of Total Probability
    val_ens = evaluate_predictions(y_va_a, 0.5 * p_va_dir + 0.5 * p_va_tot)
    test_ens = evaluate_predictions(y_te_a, 0.5 * p_te_dir + 0.5 * p_te_tot)
    elapsed = time.perf_counter() - t0_clock

    res_tot: ExperimentResult = {
        "experiment": "exp07_total_prob_decomp_t1",
        "model_family": f"TotalProb3HeadLGBM(n_est={n1}/{n2}/{n3}, cv_selected=True)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(features),
        "features": list(features),
        "git_sha": sha,
        "train_cv": cv_tot,
        "val": val_tot,
        "test": test_tot,
        "notes": (
            f"Pruned 33 feat | Direct Val ROC={val_dir['roc_auc']:.4f}, "
            f"Product P(a|l)*P(l) Val ROC={val_prod['roc_auc']:.4f}, "
            f"50/50 Ensemble Val ROC={val_ens['roc_auc']:.4f}, Test ROC={test_ens['roc_auc']:.4f}"
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(json.dumps(res_tot, indent=2) + "\n", "utf-8")

    print(
        f"[exp07] Pruned 33 feat finished in {elapsed:.2f}s "
        f"(direct n_est={it_dir} | 3-head n_est={n1}/{n2}/{n3})"
    )
    print(
        f"  Train 5-fold CV Direct (33)    : ROC={cv_dir['roc_auc_mean']:.4f} "
        f"(+/- {cv_dir['roc_auc_std']:.4f}) | PR={cv_dir['pr_auc_mean']:.4f}"
    )
    print(
        f"  Train 5-fold CV TotalProb (33) : ROC={cv_tot['roc_auc_mean']:.4f} "
        f"(+/- {cv_tot['roc_auc_std']:.4f}) | PR={cv_tot['pr_auc_mean']:.4f}"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, untouched) ---")
    print(_format_row("A. Direct (33 feat)", val_dir))
    print(_format_row("B. P(a|l)*P(l) only", val_prod))
    print(_format_row("C. Full TotalProb", val_tot))
    print(_format_row("D. 50/50 Direct+Tot", val_ens))
    print("\n--- HOLDOUT TEST (May-Oct 2018, untouched) ---")
    print(_format_row("A. Direct (33 feat)", test_dir))
    print(_format_row("B. P(a|l)*P(l) only", test_prod))
    print(_format_row("C. Full TotalProb", test_tot))
    print(_format_row("D. 50/50 Direct+Tot", test_ens))


if __name__ == "__main__":
    main()
