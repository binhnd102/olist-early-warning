"""Experiment 04: Pruned LightGBM T0 (22 features) & T1 (29 features) — dropping 8 dead features.

Verifies whether pruning zero/subsumed features (<0.3% gain in exp03) holds or improves
5-fold Train TimeSeriesSplit, untouched Validation, and Holdout Test while simplifying serving.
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
from src.contracts.feature_sets import T0_PRUNED_FEATURES, T1_PRUNED_FEATURES
from src.data.splits import load_chronological_splits
from src.evaluation.metrics import ExperimentResult, get_git_sha


def main(argv: list[str] | None = None) -> None:
    """Run pruned LightGBM T0 (22 feat) and T1 (29 feat) with 5-fold Train CV."""
    parser = argparse.ArgumentParser(description="Exp04: Pruned LightGBM T0 & T1.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp04_pruned_lgbm"))
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    sha = get_git_sha()

    m_t0, it_t0, cv_t0, val_t0, test_t0 = _run_lgbm_pipeline(
        splits.train, splits.val, splits.test, T0_PRUNED_FEATURES, Checkpoint.T0, args.n_splits
    )
    m_t1, it_t1, cv_t1, val_t1, test_t1 = _run_lgbm_pipeline(
        splits.train, splits.val, splits.test, T1_PRUNED_FEATURES, Checkpoint.T1, args.n_splits
    )
    elapsed = time.perf_counter() - t0_clock

    res_t0: ExperimentResult = {
        "experiment": "exp04_pruned_lgbm_t0",
        "model_family": f"LGBMClassifier(n_estimators={it_t0}, cv_selected=True)",
        "checkpoint": Checkpoint.T0.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T0_PRUNED_FEATURES),
        "features": list(T0_PRUNED_FEATURES),
        "git_sha": sha,
        "train_cv": cv_t0,
        "val": val_t0,
        "test": test_t0,
        "notes": (
            f"Pruned 7 dead T0 features | Top: {_top_gain_features(m_t0, T0_PRUNED_FEATURES, 5)}"
        ),
    }
    res_t1: ExperimentResult = {
        "experiment": "exp04_pruned_lgbm_t1",
        "model_family": f"LGBMClassifier(n_estimators={it_t1}, cv_selected=True)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T1_PRUNED_FEATURES),
        "features": list(T1_PRUNED_FEATURES),
        "git_sha": sha,
        "train_cv": cv_t1,
        "val": val_t1,
        "test": test_t1,
        "notes": (
            f"Pruned 8 dead T1 features | Top: {_top_gain_features(m_t1, T1_PRUNED_FEATURES, 6)}"
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results_t0.json").write_text(json.dumps(res_t0, indent=2) + "\n", "utf-8")
    (args.out_dir / "results.json").write_text(json.dumps(res_t1, indent=2) + "\n", "utf-8")

    print(
        f"[exp04] Pruned LGBM finished in {elapsed:.2f}s "
        f"(T0: 22 feat n_est={it_t0} | T1: 29 feat n_est={it_t1})"
    )
    print(
        f"  Train 5-fold CV T0 (22 feat): ROC={cv_t0['roc_auc_mean']:.4f} "
        f"(+/- {cv_t0['roc_auc_std']:.4f}) | PR={cv_t0['pr_auc_mean']:.4f} "
        f"| P@5%={cv_t0['p_at_05_mean']*100:.1f}%"
    )
    print(
        f"  Train 5-fold CV T1 (29 feat): ROC={cv_t1['roc_auc_mean']:.4f} "
        f"(+/- {cv_t1['roc_auc_std']:.4f}) | PR={cv_t1['pr_auc_mean']:.4f} "
        f"| P@5%={cv_t1['p_at_05_mean']*100:.1f}%"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, untouched) ---")
    print(_format_row("T0 Pruned (22 feat)", val_t0))
    print(_format_row("T1 Pruned (29 feat)", val_t1))
    print("\n--- HOLDOUT TEST (May-Oct 2018, untouched) ---")
    print(_format_row("T0 Pruned (22 feat)", test_t0))
    print(_format_row("T1 Pruned (29 feat)", test_t1))


if __name__ == "__main__":
    main()
