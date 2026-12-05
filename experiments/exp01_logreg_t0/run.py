"""Experiment 01: Stupid baseline (Dummy prior) + Simple baseline (LogisticRegression at T0).

Fits preprocessing and models strictly on `train.parquet` (`has_items == True` to avoid
the retrospective itemless-cancellation artifact), evaluates on chronological Val & Test,
and writes `experiments/exp01_logreg_t0/results.json`.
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
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.contracts.feature_glossary import FEATURE_GLOSSARY, Checkpoint
from src.contracts.feature_sets import T0_BASE_FEATURES, extract_feature_set
from src.data.splits import load_chronological_splits
from src.evaluation.metrics import (
    ExperimentResult,
    SplitMetrics,
    evaluate_predictions,
    get_git_sha,
)


def _prepare_t0_cohort(df: pd.DataFrame) -> tuple[pd.DataFrame, NDArray[np.int64]]:
    """Filter to `has_items == True` and extract explicit T0 contract-verified features."""
    scoped = df.loc[df["has_items"].astype(bool)].reset_index(drop=True)
    x_df = extract_feature_set(
        scoped,
        features=T0_BASE_FEATURES,
        max_checkpoint=Checkpoint.T0,
    )
    for col in x_df.columns:
        if FEATURE_GLOSSARY[col].dtype == "bool":
            x_df[col] = x_df[col].astype("float64")
    y_arr = scoped["y_angry"].to_numpy(dtype=np.int64)
    return x_df, y_arr


def _build_logreg_pipeline(x_train: pd.DataFrame) -> Pipeline:
    """Build fit-on-train-only preprocessing + L2 LogisticRegression pipeline."""
    num_cols = [c for c in x_train.columns if FEATURE_GLOSSARY[c].dtype in ("float64", "int64")]
    bool_cols = [c for c in x_train.columns if FEATURE_GLOSSARY[c].dtype == "bool"]
    cat_cols = [c for c in x_train.columns if FEATURE_GLOSSARY[c].dtype == "string"]

    num_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    bool_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20,
                    sparse_output=True,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("bool", bool_pipe, bool_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]
    )


def _format_split_row(label: str, m: SplitMetrics) -> str:
    k05 = m["top_k"]["k05"]
    k10 = m["top_k"]["k10"]
    k20 = m["top_k"]["k20"]
    return (
        f"{label:22s} | ROC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | "
        f"Brier={m['brier_score']:.4f} | ECE={m['ece']:.4f} | "
        f"P@5%={k05['precision']*100:5.1f}% ({k05['lift']:.2f}x) | "
        f"P@10%={k10['precision']*100:5.1f}% ({k10['lift']:.2f}x) | "
        f"P@20%={k20['precision']*100:5.1f}% ({k20['lift']:.2f}x)"
    )


def main(argv: list[str] | None = None) -> None:
    """Run Dummy (stupid) and LogisticRegression (simple) baselines at T0."""
    parser = argparse.ArgumentParser(description="Exp01: Dummy + LogReg T0 baseline.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument(
        "--results-path",
        type=Path,
        default=Path("experiments/exp01_logreg_t0/results.json"),
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    x_tr, y_tr = _prepare_t0_cohort(splits.train)
    x_va, y_va = _prepare_t0_cohort(splits.val)
    x_te, y_te = _prepare_t0_cohort(splits.test)

    # 1. Stupid baseline: constant prior probability from Train
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(x_tr, y_tr)
    dummy_val = evaluate_predictions(y_va, np.asarray(dummy.predict_proba(x_va)[:, 1]))
    dummy_test = evaluate_predictions(y_te, np.asarray(dummy.predict_proba(x_te)[:, 1]))

    # 2. Simple baseline: L2 LogisticRegression on strictly T0 features
    pipe = _build_logreg_pipeline(x_tr)
    pipe.fit(x_tr, y_tr)
    lr_val = evaluate_predictions(y_va, np.asarray(pipe.predict_proba(x_va)[:, 1]))
    lr_test = evaluate_predictions(y_te, np.asarray(pipe.predict_proba(x_te)[:, 1]))
    elapsed = time.perf_counter() - t0

    result: ExperimentResult = {
        "experiment": "exp01_logreg_t0",
        "model_family": "LogisticRegression(C=1.0)",
        "checkpoint": Checkpoint.T0.value,
        "cohort_filter": "has_items == True",
        "n_features": int(x_tr.shape[1]),
        "features": list(T0_BASE_FEATURES),
        "git_sha": get_git_sha(),
        "val": lr_val,
        "test": lr_test,
        "notes": (
            f"Stupid baseline (Dummy prior) Val ROC={dummy_val['roc_auc']:.4f}, "
            f"PR={dummy_val['pr_auc']:.4f}, Brier={dummy_val['brier_score']:.4f}; "
            f"Test ROC={dummy_test['roc_auc']:.4f}, PR={dummy_test['pr_auc']:.4f}."
        ),
    }

    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    args.results_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"[exp01] Cohort: has_items==True | Train={len(x_tr):,} | Val={len(x_va):,} "
        f"(base={lr_val['base_rate']*100:.2f}%) | Test={len(x_te):,} "
        f"(base={lr_test['base_rate']*100:.2f}%) | {x_tr.shape[1]} T0 features | {elapsed:.2f}s"
    )
    print("\n--- VALIDATION (Mar-Apr 2018) ---")
    print(_format_split_row("Dummy (Prior)", dummy_val))
    print(_format_split_row("LogReg (T0 Simple)", lr_val))
    print("\n--- HOLDOUT TEST (May-Oct 2018) ---")
    print(_format_split_row("Dummy (Prior)", dummy_test))
    print(_format_split_row("LogReg (T0 Simple)", lr_test))
    print(f"\n[exp01] Saved {args.results_path}")


if __name__ == "__main__":
    main()
