"""Experiment 02: LightGBM at T0 (28 features) vs. LightGBM at T1 (33 features).

Uses explicit frozen feature sets validated by `enforce_contract`, freezes categorical
vocabularies strictly on `train.parquet`, applies early stopping on `val.parquet`, and
evaluates once on untouched `test.parquet`.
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


def _prepare_lgbm_frames(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: tuple[str, ...],
    checkpoint: Checkpoint,
) -> tuple[
    pd.DataFrame,
    NDArray[np.int64],
    pd.DataFrame,
    NDArray[np.int64],
    pd.DataFrame,
    NDArray[np.int64],
    list[str],
]:
    """Filter to `has_items == True`, enforce contract, and freeze Train categorical dtypes."""
    tr_sc = train_df.loc[train_df["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = val_df.loc[val_df["has_items"].astype(bool)].reset_index(drop=True)
    te_sc = test_df.loc[test_df["has_items"].astype(bool)].reset_index(drop=True)

    x_tr = extract_feature_set(tr_sc, features=features, max_checkpoint=checkpoint)
    x_va = extract_feature_set(va_sc, features=features, max_checkpoint=checkpoint)
    x_te = extract_feature_set(te_sc, features=features, max_checkpoint=checkpoint)

    cat_cols = [c for c in features if FEATURE_GLOSSARY[c].dtype == "string"]
    for col in cat_cols:
        cats = pd.Index(sorted(x_tr[col].astype(str).unique()))
        cat_type = pd.CategoricalDtype(categories=cats)
        for frame in (x_tr, x_va, x_te):
            vals = frame[col].astype(str)
            frame[col] = vals.where(vals.isin(cats)).astype(cat_type)

    y_tr = tr_sc["y_angry"].to_numpy(dtype=np.int64)
    y_va = va_sc["y_angry"].to_numpy(dtype=np.int64)
    y_te = te_sc["y_angry"].to_numpy(dtype=np.int64)
    return x_tr, y_tr, x_va, y_va, x_te, y_te, cat_cols


def _train_lgbm(
    x_tr: pd.DataFrame,
    y_tr: NDArray[np.int64],
    x_va: pd.DataFrame,
    y_va: NDArray[np.int64],
    cat_cols: list[str],
) -> lgb.LGBMClassifier:
    """Fit regularized LightGBM classifier with early stopping on Validation logloss."""
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1000,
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
    model.fit(
        x_tr,
        y_tr,
        eval_X=x_va,
        eval_y=y_va,
        eval_metric="binary_logloss",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    return model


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
    """Train and evaluate LightGBM at T0 and T1 on chronological splits."""
    parser = argparse.ArgumentParser(description="Exp02: LightGBM T0 vs T1.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp02_lgbm_t0_t1"))
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    sha = get_git_sha()

    # --- Model A: LightGBM at T0 (28 explicit features) ---
    x_tr0, y_tr0, x_va0, y_va0, x_te0, y_te0, cats0 = _prepare_lgbm_frames(
        splits.train, splits.val, splits.test, T0_BASE_FEATURES, Checkpoint.T0
    )
    model_t0 = _train_lgbm(x_tr0, y_tr0, x_va0, y_va0, cats0)
    m_t0_val = evaluate_predictions(
        y_va0, np.asarray(model_t0.predict_proba(x_va0), dtype=np.float64)[:, 1]
    )
    m_t0_test = evaluate_predictions(
        y_te0, np.asarray(model_t0.predict_proba(x_te0), dtype=np.float64)[:, 1]
    )

    # --- Model B: LightGBM at T1 (33 explicit features) ---
    x_tr1, y_tr1, x_va1, y_va1, x_te1, y_te1, cats1 = _prepare_lgbm_frames(
        splits.train, splits.val, splits.test, T1_BASE_FEATURES, Checkpoint.T1
    )
    model_t1 = _train_lgbm(x_tr1, y_tr1, x_va1, y_va1, cats1)
    m_t1_val = evaluate_predictions(
        y_va1, np.asarray(model_t1.predict_proba(x_va1), dtype=np.float64)[:, 1]
    )
    m_t1_test = evaluate_predictions(
        y_te1, np.asarray(model_t1.predict_proba(x_te1), dtype=np.float64)[:, 1]
    )
    elapsed = time.perf_counter() - t0_clock

    res_t0: ExperimentResult = {
        "experiment": "exp02_lgbm_t0",
        "model_family": f"LGBMClassifier(best_iter={model_t0.best_iteration_})",
        "checkpoint": Checkpoint.T0.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T0_BASE_FEATURES),
        "features": list(T0_BASE_FEATURES),
        "git_sha": sha,
        "val": m_t0_val,
        "test": m_t0_test,
        "notes": f"Top gain: {_top_gain_features(model_t0, T0_BASE_FEATURES, n=5)}",
    }
    res_t1: ExperimentResult = {
        "experiment": "exp02_lgbm_t1",
        "model_family": f"LGBMClassifier(best_iter={model_t1.best_iteration_})",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T1_BASE_FEATURES),
        "features": list(T1_BASE_FEATURES),
        "git_sha": sha,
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
        f"[exp02] LightGBM T0 (iter={model_t0.best_iteration_}) & T1 "
        f"(iter={model_t1.best_iteration_}) finished in {elapsed:.2f}s"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, base=17.79%) ---")
    print(_format_row("LGBM (T0 · 28 feat)", m_t0_val))
    print(_format_row("LGBM (T1 · 33 feat)", m_t1_val))
    print("\n--- HOLDOUT TEST (May-Oct 2018, base=10.96%) ---")
    print(_format_row("LGBM (T0 · 28 feat)", m_t0_test))
    print(_format_row("LGBM (T1 · 33 feat)", m_t1_test))
    print(f"\n[exp02] Top T0 Gain: {_top_gain_features(model_t0, T0_BASE_FEATURES, n=8)}")
    print(f"[exp02] Top T1 Gain: {_top_gain_features(model_t1, T1_BASE_FEATURES, n=8)}")


if __name__ == "__main__":
    main()
