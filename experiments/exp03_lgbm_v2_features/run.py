"""Experiment 03: Error-driven P1/P2 features (route corridor + transit/ETA ratios) & P4 ablation.

Evaluates 5-fold expanding-window `TimeSeriesSplit` inside `Train` (keeping `Val` & `Test`
100% untouched during model fitting) across:
  - T0 V2 (no purchase_month): 29 features
  - T1 V2 (no purchase_month): 37 features
  - T1 V2 (with purchase_month): 38 features (P4 ablation)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from experiments.exp02_lgbm_t0_t1.run import (
    _format_row,
    _run_lgbm_pipeline,
    _top_gain_features,
)
from src.contracts.feature_glossary import Checkpoint
from src.contracts.feature_sets import (
    T0_V2_FEATURES,
    T1_V2_FEATURES,
    T1_V2_WITH_MONTH_FEATURES,
)
from src.data.splits import load_chronological_splits
from src.evaluation.metrics import ExperimentResult, get_git_sha


def main(argv: list[str] | None = None) -> None:
    """Run exp03 V2 feature sets and P4 purchase_month ablation."""
    parser = argparse.ArgumentParser(description="Exp03: LightGBM V2 interactions + P4 ablation.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp03_lgbm_v2_features"),
    )
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    sha = get_git_sha()

    m_t0, it_t0, cv_t0, val_t0, test_t0 = _run_lgbm_pipeline(
        splits.train, splits.val, splits.test, T0_V2_FEATURES, Checkpoint.T0, args.n_splits
    )
    m_t1_nom, it_t1_nom, cv_t1_nom, val_t1_nom, test_t1_nom = _run_lgbm_pipeline(
        splits.train, splits.val, splits.test, T1_V2_FEATURES, Checkpoint.T1, args.n_splits
    )
    m_t1_wm, it_t1_wm, cv_t1_wm, val_t1_wm, test_t1_wm = _run_lgbm_pipeline(
        splits.train,
        splits.val,
        splits.test,
        T1_V2_WITH_MONTH_FEATURES,
        Checkpoint.T1,
        args.n_splits,
    )
    elapsed = time.perf_counter() - t0_clock

    res_t0: ExperimentResult = {
        "experiment": "exp03_lgbm_t0_v2",
        "model_family": f"LGBMClassifier(n_estimators={it_t0}, cv_selected=True)",
        "checkpoint": Checkpoint.T0.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T0_V2_FEATURES),
        "features": list(T0_V2_FEATURES),
        "git_sha": sha,
        "train_cv": cv_t0,
        "val": val_t0,
        "test": test_t0,
        "notes": f"No purchase_month | Top gain: {_top_gain_features(m_t0, T0_V2_FEATURES, n=5)}",
    }
    res_t1_nom: ExperimentResult = {
        "experiment": "exp03_lgbm_t1_v2_no_month",
        "model_family": f"LGBMClassifier(n_estimators={it_t1_nom}, cv_selected=True)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T1_V2_FEATURES),
        "features": list(T1_V2_FEATURES),
        "git_sha": sha,
        "train_cv": cv_t1_nom,
        "val": val_t1_nom,
        "test": test_t1_nom,
        "notes": (
            f"P1+P2+P4 (drop purchase_month) | "
            f"Top gain: {_top_gain_features(m_t1_nom, T1_V2_FEATURES, n=6)}"
        ),
    }
    res_t1_wm: ExperimentResult = {
        "experiment": "exp03_lgbm_t1_v2_with_month",
        "model_family": f"LGBMClassifier(n_estimators={it_t1_wm}, cv_selected=True)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T1_V2_WITH_MONTH_FEATURES),
        "features": list(T1_V2_WITH_MONTH_FEATURES),
        "git_sha": sha,
        "train_cv": cv_t1_wm,
        "val": val_t1_wm,
        "test": test_t1_wm,
        "notes": (
            f"P1+P2 (keep purchase_month) | "
            f"Top gain: {_top_gain_features(m_t1_wm, T1_V2_WITH_MONTH_FEATURES, n=6)}"
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results_t0.json").write_text(json.dumps(res_t0, indent=2) + "\n", "utf-8")
    (args.out_dir / "results_t1_with_month.json").write_text(
        json.dumps(res_t1_wm, indent=2) + "\n", "utf-8"
    )
    (args.out_dir / "results.json").write_text(json.dumps(res_t1_nom, indent=2) + "\n", "utf-8")

    print(
        f"[exp03] Finished in {elapsed:.2f}s "
        f"(T0 n_est={it_t0}, T1-no-month n_est={it_t1_nom}, T1+month n_est={it_t1_wm})"
    )
    print(
        f"  Train 5-fold CV T0 V2        : ROC={cv_t0['roc_auc_mean']:.4f} "
        f"(+/- {cv_t0['roc_auc_std']:.4f}) | PR={cv_t0['pr_auc_mean']:.4f} "
        f"| P@5%={cv_t0['p_at_05_mean']*100:.1f}%"
    )
    print(
        f"  Train 5-fold CV T1 V2 (no m) : ROC={cv_t1_nom['roc_auc_mean']:.4f} "
        f"(+/- {cv_t1_nom['roc_auc_std']:.4f}) | PR={cv_t1_nom['pr_auc_mean']:.4f} "
        f"| P@5%={cv_t1_nom['p_at_05_mean']*100:.1f}%"
    )
    print(
        f"  Train 5-fold CV T1 V2 (+m)   : ROC={cv_t1_wm['roc_auc_mean']:.4f} "
        f"(+/- {cv_t1_wm['roc_auc_std']:.4f}) | PR={cv_t1_wm['pr_auc_mean']:.4f} "
        f"| P@5%={cv_t1_wm['p_at_05_mean']*100:.1f}%"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, 100% untouched during fit) ---")
    print(_format_row("T0 V2 (no month)", val_t0))
    print(_format_row("T1 V2 (no month)", val_t1_nom))
    print(_format_row("T1 V2 (+month)", val_t1_wm))
    print("\n--- HOLDOUT TEST (May-Oct 2018, 100% untouched) ---")
    print(_format_row("T0 V2 (no month)", test_t0))
    print(_format_row("T1 V2 (no month)", test_t1_nom))
    print(_format_row("T1 V2 (+month)", test_t1_wm))
    print(f"\n[exp03] Top T1 V2 (no month) Gain: {_top_gain_features(m_t1_nom, T1_V2_FEATURES, 8)}")


if __name__ == "__main__":
    main()
