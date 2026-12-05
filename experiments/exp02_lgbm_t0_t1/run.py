"""Experiment 02: LightGBM at T0 (28 features) vs. LightGBM at T1 (33 features).

Runs 5-fold expanding-window `TimeSeriesSplit` inside `train.parquet` (freezing categorical
vocabularies strictly inside each fold and selecting `n_estimators = median(fold_best_iters)`).
Refits on full `train.parquet` without ever touching `val.parquet` for early stopping, keeping
both `val` and `test` completely clean.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.contracts.feature_glossary import FEATURE_GLOSSARY, Checkpoint
from src.contracts.feature_sets import (
    T0_BASE_FEATURES,
    T1_BASE_FEATURES,
    extract_feature_set,
)
from src.data.splits import load_chronological_splits
from src.evaluation.metrics import (
    ExperimentResult,
    SplitMetrics,
    evaluate_predictions,
    get_git_sha,
)
from src.evaluation.temporal_cv import CVSummary, iter_temporal_folds, summarize_cv_folds


def _freeze_categories(
    fit_df: pd.DataFrame,
    other_dfs: tuple[pd.DataFrame, ...],
    cat_cols: list[str],
) -> tuple[pd.DataFrame, tuple[pd.DataFrame, ...]]:
    """Freeze categorical vocabularies on `fit_df` ONLY (unseen values map to NaN)."""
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


def _make_lgbm(n_estimators: int = 1000) -> lgb.LGBMClassifier:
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


def _run_lgbm_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: tuple[str, ...],
    checkpoint: Checkpoint,
    n_splits: int = 5,
) -> tuple[lgb.LGBMClassifier, int, CVSummary, SplitMetrics, SplitMetrics]:
    """Run 5-fold TimeSeriesSplit inside Train, pick median best_iter, and fit full Train."""
    tr_sc = train_df.loc[train_df["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = val_df.loc[val_df["has_items"].astype(bool)].reset_index(drop=True)
    te_sc = test_df.loc[test_df["has_items"].astype(bool)].reset_index(drop=True)

    x_tr_raw = extract_feature_set(tr_sc, features=features, max_checkpoint=checkpoint)
    x_va_raw = extract_feature_set(va_sc, features=features, max_checkpoint=checkpoint)
    x_te_raw = extract_feature_set(te_sc, features=features, max_checkpoint=checkpoint)

    y_tr = tr_sc["y_angry"].to_numpy(dtype=np.int64)
    y_va = va_sc["y_angry"].to_numpy(dtype=np.int64)
    y_te = te_sc["y_angry"].to_numpy(dtype=np.int64)
    cat_cols = [c for c in features if FEATURE_GLOSSARY[c].dtype == "string"]

    # 1. 5-fold expanding-window CV inside Train (early stopping per fold, Val untouched!)
    fold_metrics: list[SplitMetrics] = []
    fold_iters: list[int] = []
    for tr_idx, va_idx in iter_temporal_folds(tr_sc, n_splits=n_splits):
        x_f_tr, (x_f_va,) = _freeze_categories(
            x_tr_raw.iloc[tr_idx], (x_tr_raw.iloc[va_idx],), cat_cols
        )
        fold_model = _make_lgbm(n_estimators=1000)
        fold_model.fit(
            x_f_tr,
            y_tr[tr_idx],
            eval_X=x_f_va,
            eval_y=y_tr[va_idx],
            eval_metric="binary_logloss",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        best_iter = max(25, int(fold_model.best_iteration_ or 100))
        fold_iters.append(best_iter)
        va_prob = np.asarray(fold_model.predict_proba(x_f_va), dtype=np.float64)[:, 1]
        fold_metrics.append(evaluate_predictions(y_tr[va_idx], va_prob))

    cv_summary = summarize_cv_folds(fold_metrics)
    chosen_n_estimators = int(round(float(np.median(fold_iters))))

    # 2. Refit on full Train using CV-selected n_estimators (Val & Test 100% untouched!)
    x_tr_full, (x_va_full, x_te_full) = _freeze_categories(
        x_tr_raw, (x_va_raw, x_te_raw), cat_cols
    )
    final_model = _make_lgbm(n_estimators=chosen_n_estimators)
    final_model.fit(x_tr_full, y_tr, categorical_feature=cat_cols)

    m_val = evaluate_predictions(
        y_va, np.asarray(final_model.predict_proba(x_va_full), dtype=np.float64)[:, 1]
    )
    m_test = evaluate_predictions(
        y_te, np.asarray(final_model.predict_proba(x_te_full), dtype=np.float64)[:, 1]
    )
    return final_model, chosen_n_estimators, cv_summary, m_val, m_test


def _format_row(label: str, m: SplitMetrics) -> str:
    k05 = m["top_k"]["k05"]
    k10 = m["top_k"]["k10"]
    k20 = m["top_k"]["k20"]
    return (
        f"{label:20s} | ROC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | "
        f"Brier={m['brier_score']:.4f} | ECE={m['ece']:.4f} | "
        f"P@5%={k05['precision']*100:5.1f}% ({k05['lift']:.2f}x) | "
        f"P@10%={k10['precision']*100:5.1f}% ({k10['lift']:.2f}x) | "
        f"P@20%={k20['precision']*100:5.1f}% ({k20['lift']:.2f}x)"
    )


def _top_gain_features(model: lgb.LGBMClassifier, features: tuple[str, ...], n: int = 8) -> str:
    gains = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    total = float(gains.sum()) or 1.0
    order = np.argsort(-gains)[:n]
    parts = [f"{features[int(i)]} ({gains[int(i)] / total * 100:.1f}%)" for i in order]
    return ", ".join(parts)


def main(argv: list[str] | None = None) -> None:
    """Train and evaluate LightGBM at T0 and T1 using 5-fold TimeSeriesSplit inside Train."""
    parser = argparse.ArgumentParser(description="Exp02: LightGBM T0 vs T1 (5-fold Train CV).")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp02_lgbm_t0_t1"))
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    sha = get_git_sha()

    model_t0, iter_t0, cv_t0, m_t0_val, m_t0_test = _run_lgbm_pipeline(
        splits.train, splits.val, splits.test, T0_BASE_FEATURES, Checkpoint.T0, args.n_splits
    )
    model_t1, iter_t1, cv_t1, m_t1_val, m_t1_test = _run_lgbm_pipeline(
        splits.train, splits.val, splits.test, T1_BASE_FEATURES, Checkpoint.T1, args.n_splits
    )
    elapsed = time.perf_counter() - t0_clock

    res_t0: ExperimentResult = {
        "experiment": "exp02_lgbm_t0",
        "model_family": f"LGBMClassifier(n_estimators={iter_t0}, cv_selected=True)",
        "checkpoint": Checkpoint.T0.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T0_BASE_FEATURES),
        "features": list(T0_BASE_FEATURES),
        "git_sha": sha,
        "train_cv": cv_t0,
        "val": m_t0_val,
        "test": m_t0_test,
        "notes": f"Top gain: {_top_gain_features(model_t0, T0_BASE_FEATURES, n=5)}",
    }
    res_t1: ExperimentResult = {
        "experiment": "exp02_lgbm_t1",
        "model_family": f"LGBMClassifier(n_estimators={iter_t1}, cv_selected=True)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T1_BASE_FEATURES),
        "features": list(T1_BASE_FEATURES),
        "git_sha": sha,
        "train_cv": cv_t1,
        "val": m_t1_val,
        "test": m_t1_test,
        "notes": (
            f"T0 Val ROC={m_t0_val['roc_auc']:.4f}, PR={m_t0_val['pr_auc']:.4f} | "
            f"Top T1 gain: {_top_gain_features(model_t1, T1_BASE_FEATURES, n=5)}"
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results_t0.json").write_text(json.dumps(res_t0, indent=2) + "\n", "utf-8")
    (args.out_dir / "results.json").write_text(json.dumps(res_t1, indent=2) + "\n", "utf-8")

    print(
        f"[exp02] 5-fold Train CV -> refit T0 (n_est={iter_t0}) & T1 (n_est={iter_t1}) "
        f"in {elapsed:.2f}s"
    )
    print(
        f"  Train 5-fold CV (T0): ROC={cv_t0['roc_auc_mean']:.4f} (+/- {cv_t0['roc_auc_std']:.4f}) "
        f"| PR={cv_t0['pr_auc_mean']:.4f} (+/- {cv_t0['pr_auc_std']:.4f}) "
        f"| P@5%={cv_t0['p_at_05_mean']*100:.1f}% | P@10%={cv_t0['p_at_10_mean']*100:.1f}%"
    )
    print(
        f"  Train 5-fold CV (T1): ROC={cv_t1['roc_auc_mean']:.4f} (+/- {cv_t1['roc_auc_std']:.4f}) "
        f"| PR={cv_t1['pr_auc_mean']:.4f} (+/- {cv_t1['pr_auc_std']:.4f}) "
        f"| P@5%={cv_t1['p_at_05_mean']*100:.1f}% | P@10%={cv_t1['p_at_10_mean']*100:.1f}%"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, 100% untouched during fit) ---")
    print(_format_row("LGBM (T0 · 28 feat)", m_t0_val))
    print(_format_row("LGBM (T1 · 33 feat)", m_t1_val))
    print("\n--- HOLDOUT TEST (May-Oct 2018, 100% untouched) ---")
    print(_format_row("LGBM (T0 · 28 feat)", m_t0_test))
    print(_format_row("LGBM (T1 · 33 feat)", m_t1_test))


if __name__ == "__main__":
    main()
