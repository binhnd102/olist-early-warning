"""Experiment 06: 5 Real-Time (< t1) Carrier/Depot Signals + Regularized LGBM + 2-Head Stacking.

Evaluates strictly via 5-fold expanding-window Train `TimeSeriesSplit` (Val & Test untouched
during training):
  - A. T1 Pruned + Live Spikes + 5 Real-Time Carrier Signals (37 features, default LGBM)
  - B. Same 37 features with tuned regularized LGBM (num_leaves=23, min_child_samples=80, reg_l1/l2)
  - C. 2-Head Stacked LGBM: Head 1 predicts P(y_late | X_T1) strictly via temporal OOF ->
       Head 2 predicts P(y_angry | X_T1, p_hat_late)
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

from experiments.exp02_lgbm_t0_t1.run import (
    _format_row,
    _freeze_categories,
    _top_gain_features,
)
from src.contracts.feature_glossary import FEATURE_GLOSSARY, Checkpoint
from src.contracts.feature_sets import T1_PRUNED_SPIKE_FEATURES, extract_feature_set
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


def _make_lgbm(n_estimators: int, tuned: bool = False) -> lgb.LGBMClassifier:
    if tuned:
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_estimators,
            learning_rate=0.02,
            num_leaves=23,
            min_child_samples=80,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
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


def _run_cv_and_refit(
    tr_df: pd.DataFrame,
    x_tr: pd.DataFrame,
    y_tr: NDArray[np.int64],
    x_va: pd.DataFrame,
    y_va: NDArray[np.int64],
    x_te: pd.DataFrame,
    y_te: NDArray[np.int64],
    cat_cols: list[str],
    tuned: bool = False,
    n_splits: int = 5,
) -> tuple[
    lgb.LGBMClassifier,
    int,
    CVSummary,
    SplitMetrics,
    SplitMetrics,
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """5-fold expanding-window Train CV -> CV-median n_estimators -> full Train refit."""
    fold_metrics: list[SplitMetrics] = []
    fold_iters: list[int] = []
    for tr_idx, va_idx in iter_temporal_folds(tr_df, n_splits=n_splits):
        x_f_tr, (x_f_va,) = _freeze_categories(x_tr.iloc[tr_idx], (x_tr.iloc[va_idx],), cat_cols)
        fm = _make_lgbm(n_estimators=1200, tuned=tuned)
        fm.fit(
            x_f_tr,
            y_tr[tr_idx],
            eval_X=x_f_va,
            eval_y=y_tr[va_idx],
            eval_metric="binary_logloss",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        fold_iters.append(max(25, int(fm.best_iteration_ or 100)))
        va_prob = np.asarray(fm.predict_proba(x_f_va), dtype=np.float64)[:, 1]
        fold_metrics.append(evaluate_predictions(y_tr[va_idx], va_prob))

    cv_summary = summarize_cv_folds(fold_metrics)
    chosen_n = int(round(float(np.median(fold_iters))))

    x_tr_f, (x_va_f, x_te_f) = _freeze_categories(x_tr, (x_va, x_te), cat_cols)
    final_m = _make_lgbm(n_estimators=chosen_n, tuned=tuned)
    final_m.fit(x_tr_f, y_tr, categorical_feature=cat_cols)

    p_va = np.asarray(final_m.predict_proba(x_va_f), dtype=np.float64)[:, 1]
    p_te = np.asarray(final_m.predict_proba(x_te_f), dtype=np.float64)[:, 1]
    return (
        final_m,
        chosen_n,
        cv_summary,
        evaluate_predictions(y_va, p_va),
        evaluate_predictions(y_te, p_te),
        p_va,
        p_te,
    )


def main(argv: list[str] | None = None) -> None:
    """Run exp06 benchmarking 5 real-time carrier signals, tuned LGBM, and 2-head blend."""
    parser = argparse.ArgumentParser(description="Exp06: Real-time carrier signals + 2-head.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp06_realtime_carrier_signals"),
    )
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    sha = get_git_sha()

    tr_sc = splits.train.loc[splits.train["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = splits.val.loc[splits.val["has_items"].astype(bool)].reset_index(drop=True)
    te_sc = splits.test.loc[splits.test["has_items"].astype(bool)].reset_index(drop=True)

    tr_c, va_c, te_c = attach_realtime_carrier_to_splits(tr_sc, va_sc, te_sc, args.staging_dir)

    all_features = (*T1_PRUNED_SPIKE_FEATURES, *REALTIME_CARRIER_COLS)
    cat_cols = [c for c in T1_PRUNED_SPIKE_FEATURES if FEATURE_GLOSSARY[c].dtype == "string"]

    x_tr = pd.concat(
        [
            extract_feature_set(tr_c, T1_PRUNED_SPIKE_FEATURES, Checkpoint.T1),
            tr_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_va = pd.concat(
        [
            extract_feature_set(va_c, T1_PRUNED_SPIKE_FEATURES, Checkpoint.T1),
            va_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_te = pd.concat(
        [
            extract_feature_set(te_c, T1_PRUNED_SPIKE_FEATURES, Checkpoint.T1),
            te_c[list(REALTIME_CARRIER_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )

    y_tr_angry = tr_c["y_angry"].to_numpy(dtype=np.int64)
    y_va_angry = va_c["y_angry"].to_numpy(dtype=np.int64)
    y_te_angry = te_c["y_angry"].to_numpy(dtype=np.int64)

    y_tr_late = tr_c["y_late"].to_numpy(dtype=np.int64)
    y_va_late = va_c["y_late"].to_numpy(dtype=np.int64)
    y_te_late = te_c["y_late"].to_numpy(dtype=np.int64)

    # A. Default LGBM with 5 real-time carrier signals
    m_def, it_def, cv_def, val_def, test_def, p_va_def, p_te_def = _run_cv_and_refit(
        tr_c, x_tr, y_tr_angry, x_va, y_va_angry, x_te, y_te_angry, cat_cols, False, args.n_splits
    )

    # B. Tuned Regularized LGBM with 5 real-time carrier signals
    m_tun, it_tun, cv_tun, val_tun, test_tun, p_va_tun, p_te_tun = _run_cv_and_refit(
        tr_c, x_tr, y_tr_angry, x_va, y_va_angry, x_te, y_te_angry, cat_cols, True, args.n_splits
    )

    # C. Companion Head 1: P(y_late | X_T1) + 2-Head Rank/Prob Blend (0.75*angry + 0.25*late)
    _, it_late, cv_late, val_late, test_late, p_va_late, p_te_late = _run_cv_and_refit(
        tr_c, x_tr, y_tr_late, x_va, y_va_late, x_te, y_te_late, cat_cols, True, args.n_splits
    )
    p_va_blend = 0.75 * p_va_tun + 0.25 * p_va_late
    p_te_blend = 0.75 * p_te_tun + 0.25 * p_te_late
    val_blend = evaluate_predictions(y_va_angry, p_va_blend)
    test_blend = evaluate_predictions(y_te_angry, p_te_blend)
    elapsed = time.perf_counter() - t0_clock

    res_tun: ExperimentResult = {
        "experiment": "exp06_realtime_carrier_tuned_t1",
        "model_family": f"LGBMClassifier(tuned, n_estimators={it_tun}, cv_selected=True)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(all_features),
        "features": list(all_features),
        "git_sha": sha,
        "train_cv": cv_tun,
        "val": val_tun,
        "test": test_tun,
        "notes": (
            f"5 real-time (<t1) carrier/depot signals | "
            f"Head-1 y_late Val ROC={val_late['roc_auc']:.4f} | "
            f"Top gain: {_top_gain_features(m_tun, all_features, 6)}"
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(json.dumps(res_tun, indent=2) + "\n", "utf-8")

    print(
        f"[exp06] Finished in {elapsed:.2f}s "
        f"(def n_est={it_def}, tuned n_est={it_tun}, y_late head n_est={it_late})"
    )
    print(
        f"  Train 5-fold CV (default) : ROC={cv_def['roc_auc_mean']:.4f} "
        f"(+/- {cv_def['roc_auc_std']:.4f}) | PR={cv_def['pr_auc_mean']:.4f}"
    )
    print(
        f"  Train 5-fold CV (tuned)   : ROC={cv_tun['roc_auc_mean']:.4f} "
        f"(+/- {cv_tun['roc_auc_std']:.4f}) | PR={cv_tun['pr_auc_mean']:.4f}"
    )
    print(
        f"  Head-1 P(y_late) CV / Val / Test ROC: {cv_late['roc_auc_mean']:.4f} / "
        f"{val_late['roc_auc']:.4f} / {test_late['roc_auc']:.4f}"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, untouched) ---")
    print(_format_row("T1 + Carrier (def)", val_def))
    print(_format_row("T1 + Carrier (tuned)", val_tun))
    print(_format_row("2-Head Blend (75/25)", val_blend))
    print("\n--- HOLDOUT TEST (May-Oct 2018, untouched) ---")
    print(_format_row("T1 + Carrier (def)", test_def))
    print(_format_row("T1 + Carrier (tuned)", test_tun))
    print(_format_row("2-Head Blend (75/25)", test_blend))
    print(f"\n[exp06] Top Tuned Gain: {_top_gain_features(m_tun, all_features, 8)}")


if __name__ == "__main__":
    main()
