"""Experiment 08: 3-State Delivery Severity Law of Total Probability (Pruned 33 features).

Decomposes P(y_angry = 1 | X) across 3 mutually exclusive delivery severity outcomes:
  S = 0: On-Time (delay <= 0d, delivered)         -> ~9.5% angry
  S = 1: Mild Late (0 < delay <= 5d)              -> ~31.4% angry
  S = 2: Severe Late (delay > 5d) or Undelivered  -> ~77.0% angry

Formula:
  P(y_angry = 1 | X) = sum_{s in {0,1,2}} P(y_angry = 1 | S = s, X) * P(S = s | X)

Strictly uses 5-fold expanding-window Train `TimeSeriesSplit`; Val & Test untouched during fit.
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


def _build_severity_labels(
    df: pd.DataFrame,
    orders_stg: pd.DataFrame,
) -> NDArray[np.int64]:
    """Compute 3-class delivery severity label: 0=on_time, 1=mild_1_5d, 2=severe_or_undeliv."""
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


def _make_multiclass_lgbm(n_estimators: int) -> lgb.LGBMClassifier:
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


def _make_small_head_lgbm(n_estimators: int) -> lgb.LGBMClassifier:
    """Slightly more regularized binary head for smaller conditional strata (e.g. S=1 mild late)."""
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


def _run_3state_total_prob(
    tr_df: pd.DataFrame,
    x_tr: pd.DataFrame,
    y_tr_angry: NDArray[np.int64],
    s_tr: NDArray[np.int64],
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
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[int, int, int, int],
]:
    """Train 3-state severity + 3 conditional anger heads via 5-fold Train CV & full refit."""
    cv_folds: list[SplitMetrics] = []
    it_sev: list[int] = []
    it_s0: list[int] = []
    it_s1: list[int] = []
    it_s2: list[int] = []

    for tr_idx, va_idx in iter_temporal_folds(tr_df, n_splits=n_splits):
        x_f_tr, (x_f_va,) = _freeze_categories(x_tr.iloc[tr_idx], (x_tr.iloc[va_idx],), cat_cols)
        sf_tr, sf_va = s_tr[tr_idx], s_tr[va_idx]
        ya_tr, ya_va = y_tr_angry[tr_idx], y_tr_angry[va_idx]

        # Multiclass severity head P(S = s | X)
        m_sev = _make_multiclass_lgbm(1000)
        m_sev.fit(
            x_f_tr,
            sf_tr,
            eval_X=x_f_va,
            eval_y=sf_va,
            eval_metric="multi_logloss",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        it_sev.append(max(25, int(m_sev.best_iteration_ or 100)))
        p_s = np.asarray(m_sev.predict_proba(x_f_va), dtype=np.float64)

        p_conds: list[NDArray[np.float64]] = []
        for cls_id, it_bucket in ((0, it_s0), (1, it_s1), (2, it_s2)):
            tr_m = sf_tr == cls_id
            va_m = sf_va == cls_id
            hm = _make_small_head_lgbm(1000) if cls_id == 1 else _make_lgbm(1000, tuned=False)
            hm.fit(
                x_f_tr.loc[tr_m],
                ya_tr[tr_m],
                eval_X=x_f_va.loc[va_m],
                eval_y=ya_va[va_m],
                eval_metric="binary_logloss",
                categorical_feature=cat_cols,
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            it_bucket.append(max(20, int(hm.best_iteration_ or 60)))
            p_conds.append(np.asarray(hm.predict_proba(x_f_va), dtype=np.float64)[:, 1])

        p_tot = np.clip(
            p_s[:, 0] * p_conds[0] + p_s[:, 1] * p_conds[1] + p_s[:, 2] * p_conds[2],
            0.0,
            1.0,
        )
        cv_folds.append(evaluate_predictions(ya_va, p_tot))

    cv_summary = summarize_cv_folds(cv_folds)
    n_sev = int(round(float(np.median(it_sev))))
    n0 = int(round(float(np.median(it_s0))))
    n1 = int(round(float(np.median(it_s1))))
    n2 = int(round(float(np.median(it_s2))))

    # Refit all 4 heads on full Train (Val & Test 100% untouched!)
    x_tr_f, (x_va_f, x_te_f) = _freeze_categories(x_tr, (x_va, x_te), cat_cols)

    h_sev = _make_multiclass_lgbm(n_sev)
    h_sev.fit(x_tr_f, s_tr, categorical_feature=cat_cols)
    p_va_s = np.asarray(h_sev.predict_proba(x_va_f), dtype=np.float64)
    p_te_s = np.asarray(h_sev.predict_proba(x_te_f), dtype=np.float64)

    va_terms: list[NDArray[np.float64]] = []
    te_terms: list[NDArray[np.float64]] = []
    for cls_id, n_est in ((0, n0), (1, n1), (2, n2)):
        m_cls = s_tr == cls_id
        hm = _make_small_head_lgbm(n_est) if cls_id == 1 else _make_lgbm(n_est, tuned=False)
        hm.fit(x_tr_f.loc[m_cls], y_tr_angry[m_cls], categorical_feature=cat_cols)
        va_terms.append(np.asarray(hm.predict_proba(x_va_f), dtype=np.float64)[:, 1])
        te_terms.append(np.asarray(hm.predict_proba(x_te_f), dtype=np.float64)[:, 1])

    p_va_3s = np.clip(
        p_va_s[:, 0] * va_terms[0] + p_va_s[:, 1] * va_terms[1] + p_va_s[:, 2] * va_terms[2],
        0.0,
        1.0,
    )
    p_te_3s = np.clip(
        p_te_s[:, 0] * te_terms[0] + p_te_s[:, 1] * te_terms[1] + p_te_s[:, 2] * te_terms[2],
        0.0,
        1.0,
    )

    return (
        cv_summary,
        evaluate_predictions(y_va_angry, p_va_3s),
        evaluate_predictions(y_te_angry, p_te_3s),
        p_va_3s,
        p_te_3s,
        (n_sev, n0, n1, n2),
    )


def main(argv: list[str] | None = None) -> None:
    """Run exp08 benchmarking 3-State Delivery Severity Law of Total Probability."""
    parser = argparse.ArgumentParser(description="Exp08: 3-State Delivery Severity Total Prob.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp08_severity_3state_decomp"),
    )
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    orders_stg = pd.read_parquet(args.staging_dir / "orders.parquet")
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
    s_tr = _build_severity_labels(tr_c, orders_stg)

    # Direct 33-feature head for 50/50 ensemble comparison
    _, _, _, val_dir, test_dir, p_va_dir, p_te_dir = _run_cv_and_refit(
        tr_c, x_tr, y_tr_a, x_va, y_va_a, x_te, y_te_a, cat_cols, False, args.n_splits
    )

    # 3-State Severity Law of Total Probability
    cv_3s, val_3s, test_3s, p_va_3s, p_te_3s, (ns, n0, n1, n2) = _run_3state_total_prob(
        tr_c, x_tr, y_tr_a, s_tr, x_va, y_va_a, x_te, y_te_a, cat_cols, args.n_splits
    )

    val_ens = evaluate_predictions(y_va_a, 0.5 * p_va_dir + 0.5 * p_va_3s)
    test_ens = evaluate_predictions(y_te_a, 0.5 * p_te_dir + 0.5 * p_te_3s)
    elapsed = time.perf_counter() - t0_clock

    res_3s: ExperimentResult = {
        "experiment": "exp08_severity_3state_t1",
        "model_family": f"Severity3StateTotalProbLGBM(n_est={ns}/{n0}/{n1}/{n2}, cv_selected=True)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(features),
        "features": list(features),
        "git_sha": sha,
        "train_cv": cv_3s,
        "val": val_3s,
        "test": test_3s,
        "notes": (
            f"3-state (OnTime/Mild1-5d/Severe>5d) | "
            f"50/50 Direct+3State Val ROC={val_ens['roc_auc']:.4f}, PR={val_ens['pr_auc']:.4f} | "
            f"Test ROC={test_ens['roc_auc']:.4f}, PR={test_ens['pr_auc']:.4f}"
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(json.dumps(res_3s, indent=2) + "\n", "utf-8")

    print(f"[exp08] 3-State Severity finished in {elapsed:.2f}s (n_est={ns}/{n0}/{n1}/{n2})")
    print(
        f"  Train 5-fold CV 3-State TotalProb: ROC={cv_3s['roc_auc_mean']:.4f} "
        f"(+/- {cv_3s['roc_auc_std']:.4f}) | PR={cv_3s['pr_auc_mean']:.4f}"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, untouched) ---")
    print(_format_row("Direct (33 feat)", val_dir))
    print(_format_row("3-State TotalProb", val_3s))
    print(_format_row("50/50 Direct+3State", val_ens))
    print("\n--- HOLDOUT TEST (May-Oct 2018, untouched) ---")
    print(_format_row("Direct (33 feat)", test_dir))
    print(_format_row("3-State TotalProb", test_3s))
    print(_format_row("50/50 Direct+3State", test_ens))


if __name__ == "__main__":
    main()
