"""Experiment 05: Ablate Live Workload Spikes (< t) & Past-Only Seller/Route EB Priors.

Compares on 5-fold expanding-window Train `TimeSeriesSplit` -> untouched Val & Test:
  - A. T0 / T1 Pruned + Live Workload Spikes (25 / 32 features, zero review history)
  - B. T0 / T1 Pruned + Live Spikes + Past-Only Seller & Route EB Priors (28 / 35 features,
       strictly `review_creation_date < order_purchase_timestamp`, shrinkage learned on Train)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from experiments.exp02_lgbm_t0_t1.run import (
    _format_row,
    _freeze_categories,
    _make_lgbm,
    _run_lgbm_pipeline,
    _top_gain_features,
)
from src.contracts.feature_glossary import FEATURE_GLOSSARY, Checkpoint
from src.contracts.feature_sets import (
    T0_PRUNED_SPIKE_FEATURES,
    T1_PRUNED_SPIKE_FEATURES,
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

EB_PRIOR_COLS: tuple[str, ...] = (
    "seller_eb_bad_rate",
    "seller_eb_late_rate",
    "route_eb_bad_rate",
)


def _attach_past_only_eb_priors(
    train_sc: pd.DataFrame,
    val_sc: pd.DataFrame,
    test_sc: pd.DataFrame,
    staging_dir: Path,
    seller_m: float = 20.0,
    route_m: float = 30.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute strictly `review_creation_date < purchase_ts` Empirical Bayes priors.

    Global prior rates are learned strictly on `train_sc` ONLY. An earlier order `j`
    contributes to order `i` ONLY if its outcome timestamp (`min review_creation_date`,
    falling back to `t1_cutoff_timestamp + 30d` when unreviewed) is strictly `< t_i`.
    """
    reviews = pd.read_parquet(staging_dir / "order_reviews.parquet")
    rev_ts = reviews.groupby("order_id", as_index=False).agg(
        outcome_ts=("review_creation_date", "min")
    )

    tr_angry_prior = float(train_sc["y_angry"].mean())
    tr_late_prior = float(train_sc["y_late"].mean())

    comb = pd.concat(
        [
            train_sc.assign(_split="train"),
            val_sc.assign(_split="val"),
            test_sc.assign(_split="test"),
        ],
        ignore_index=True,
    ).merge(rev_ts, on="order_id", how="left", validate="1:1")

    fallback_ts = comb["t1_cutoff_timestamp"] + pd.Timedelta(days=30)
    comb["outcome_ts"] = comb["outcome_ts"].fillna(fallback_ts)

    def _compute_group_eb(
        group_col: str,
        target_col: str,
        global_prior: float,
        strength_m: float,
    ) -> pd.Series[float]:
        n = len(comb)
        result = np.full(n, global_prior, dtype=np.float64)
        alpha = strength_m * global_prior

        buy_ns = (
            comb["order_purchase_timestamp"].astype("datetime64[ns]").astype("int64").to_numpy()
        )
        out_ns = comb["outcome_ts"].astype("datetime64[ns]").astype("int64").to_numpy()
        y_vals = comb[target_col].to_numpy(dtype=np.float64)
        keys = comb[group_col].fillna("__NONE__").astype(str).to_numpy()

        # Group indices by entity
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_keys[j] == sorted_keys[i]:
                j += 1
            if sorted_keys[i] != "__NONE__":
                idx = order[i:j]
                g_out = out_ns[idx]
                g_y = y_vals[idx]
                g_buy = buy_ns[idx]

                # Sort entity's historical events by outcome_ts
                ev_order = np.argsort(g_out, kind="mergesort")
                ev_ts = g_out[ev_order]
                ev_y_cum = np.concatenate([[0.0], np.cumsum(g_y[ev_order])])

                # Strict `< purchase_ts`: count events with outcome_ts < g_buy
                pos = np.searchsorted(ev_ts, g_buy, side="left")
                past_n = pos.astype(np.float64)
                past_bad = ev_y_cum[pos]
                result[idx] = (past_bad + alpha) / (past_n + strength_m)
            i = j
        return pd.Series(result, index=comb.index, dtype="float64")

    comb["seller_eb_bad_rate"] = _compute_group_eb(
        "primary_seller_id", "y_angry", tr_angry_prior, seller_m
    )
    comb["seller_eb_late_rate"] = _compute_group_eb(
        "primary_seller_id", "y_late", tr_late_prior, seller_m
    )
    comb["route_eb_bad_rate"] = _compute_group_eb(
        "route_state_pair", "y_angry", tr_angry_prior, route_m
    )

    tr_out = comb.loc[comb["_split"] == "train"].drop(columns=["_split", "outcome_ts"]).reset_index(
        drop=True
    )
    va_out = comb.loc[comb["_split"] == "val"].drop(columns=["_split", "outcome_ts"]).reset_index(
        drop=True
    )
    te_out = comb.loc[comb["_split"] == "test"].drop(columns=["_split", "outcome_ts"]).reset_index(
        drop=True
    )
    return tr_out, va_out, te_out


def _run_lgbm_with_eb(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    base_features: tuple[str, ...],
    checkpoint: Checkpoint,
    n_splits: int = 5,
) -> tuple[lgb.LGBMClassifier, int, CVSummary, SplitMetrics, SplitMetrics, tuple[str, ...]]:
    """Run 5-fold Train CV on base features + past-only EB priors, refit full Train."""
    x_tr = pd.concat(
        [
            extract_feature_set(tr_df, base_features, checkpoint),
            tr_df[list(EB_PRIOR_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_va = pd.concat(
        [
            extract_feature_set(va_df, base_features, checkpoint),
            va_df[list(EB_PRIOR_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )
    x_te = pd.concat(
        [
            extract_feature_set(te_df, base_features, checkpoint),
            te_df[list(EB_PRIOR_COLS)].reset_index(drop=True),
        ],
        axis=1,
    )

    all_features = (*base_features, *EB_PRIOR_COLS)
    cat_cols = [c for c in base_features if FEATURE_GLOSSARY[c].dtype == "string"]
    y_tr = tr_df["y_angry"].to_numpy(dtype=np.int64)
    y_va = va_df["y_angry"].to_numpy(dtype=np.int64)
    y_te = te_df["y_angry"].to_numpy(dtype=np.int64)

    fold_metrics: list[SplitMetrics] = []
    fold_iters: list[int] = []
    for tr_idx, va_idx in iter_temporal_folds(tr_df, n_splits=n_splits):
        x_f_tr, (x_f_va,) = _freeze_categories(x_tr.iloc[tr_idx], (x_tr.iloc[va_idx],), cat_cols)
        fm = _make_lgbm(n_estimators=1000)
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
    chosen_n_est = int(round(float(np.median(fold_iters))))

    x_tr_f, (x_va_f, x_te_f) = _freeze_categories(x_tr, (x_va, x_te), cat_cols)
    final_m = _make_lgbm(n_estimators=chosen_n_est)
    final_m.fit(x_tr_f, y_tr, categorical_feature=cat_cols)

    m_val = evaluate_predictions(
        y_va, np.asarray(final_m.predict_proba(x_va_f), dtype=np.float64)[:, 1]
    )
    m_test = evaluate_predictions(
        y_te, np.asarray(final_m.predict_proba(x_te_f), dtype=np.float64)[:, 1]
    )
    return final_m, chosen_n_est, cv_summary, m_val, m_test, all_features


def main(argv: list[str] | None = None) -> None:
    """Run exp05 ablating Live Workload Spikes and Past-Only EB Priors."""
    parser = argparse.ArgumentParser(description="Exp05: Live Spikes & Past-Only EB Priors.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp05_live_spikes_and_priors"),
    )
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    sha = get_git_sha()

    # --- Ablation A: Pruned + Live Workload Spikes ONLY (zero review history) ---
    m_sp_t0, it_sp_t0, cv_sp_t0, val_sp_t0, test_sp_t0 = _run_lgbm_pipeline(
        splits.train,
        splits.val,
        splits.test,
        T0_PRUNED_SPIKE_FEATURES,
        Checkpoint.T0,
        args.n_splits,
    )
    m_sp_t1, it_sp_t1, cv_sp_t1, val_sp_t1, test_sp_t1 = _run_lgbm_pipeline(
        splits.train,
        splits.val,
        splits.test,
        T1_PRUNED_SPIKE_FEATURES,
        Checkpoint.T1,
        args.n_splits,
    )

    # --- Ablation B: Pruned + Live Spikes + Past-Only Seller & Route EB Priors ---
    tr_sc = splits.train.loc[splits.train["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = splits.val.loc[splits.val["has_items"].astype(bool)].reset_index(drop=True)
    te_sc = splits.test.loc[splits.test["has_items"].astype(bool)].reset_index(drop=True)
    tr_eb, va_eb, te_eb = _attach_past_only_eb_priors(tr_sc, va_sc, te_sc, args.staging_dir)

    m_eb_t0, it_eb_t0, cv_eb_t0, val_eb_t0, test_eb_t0, f_eb_t0 = _run_lgbm_with_eb(
        tr_eb, va_eb, te_eb, T0_PRUNED_SPIKE_FEATURES, Checkpoint.T0, args.n_splits
    )
    m_eb_t1, it_eb_t1, cv_eb_t1, val_eb_t1, test_eb_t1, f_eb_t1 = _run_lgbm_with_eb(
        tr_eb, va_eb, te_eb, T1_PRUNED_SPIKE_FEATURES, Checkpoint.T1, args.n_splits
    )
    elapsed = time.perf_counter() - t0_clock

    res_sp_t1: ExperimentResult = {
        "experiment": "exp05a_pruned_live_spikes_t1",
        "model_family": f"LGBMClassifier(n_estimators={it_sp_t1}, cv_selected=True)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(T1_PRUNED_SPIKE_FEATURES),
        "features": list(T1_PRUNED_SPIKE_FEATURES),
        "git_sha": sha,
        "train_cv": cv_sp_t1,
        "val": val_sp_t1,
        "test": test_sp_t1,
        "notes": (
            f"Pruned + 3 Live Spikes (<t) | "
            f"Top: {_top_gain_features(m_sp_t1, T1_PRUNED_SPIKE_FEATURES, 6)}"
        ),
    }
    res_eb_t0: ExperimentResult = {
        "experiment": "exp05b_spikes_eb_priors_t0",
        "model_family": f"LGBMClassifier(n_estimators={it_eb_t0}, cv_selected=True)",
        "checkpoint": Checkpoint.T0.value,
        "cohort_filter": "has_items == True",
        "n_features": len(f_eb_t0),
        "features": list(f_eb_t0),
        "git_sha": sha,
        "train_cv": cv_eb_t0,
        "val": val_eb_t0,
        "test": test_eb_t0,
        "notes": f"Pruned + Spikes + Past-Only EB | Top: {_top_gain_features(m_eb_t0, f_eb_t0, 5)}",
    }
    res_eb_t1: ExperimentResult = {
        "experiment": "exp05b_spikes_eb_priors_t1",
        "model_family": f"LGBMClassifier(n_estimators={it_eb_t1}, cv_selected=True)",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(f_eb_t1),
        "features": list(f_eb_t1),
        "git_sha": sha,
        "train_cv": cv_eb_t1,
        "val": val_eb_t1,
        "test": test_eb_t1,
        "notes": f"Pruned + Spikes + Past-Only EB | Top: {_top_gain_features(m_eb_t1, f_eb_t1, 6)}",
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results_live_spikes_t1.json").write_text(
        json.dumps(res_sp_t1, indent=2) + "\n", "utf-8"
    )
    (args.out_dir / "results_eb_t0.json").write_text(
        json.dumps(res_eb_t0, indent=2) + "\n", "utf-8"
    )
    (args.out_dir / "results.json").write_text(json.dumps(res_eb_t1, indent=2) + "\n", "utf-8")

    print(f"[exp05] Finished in {elapsed:.2f}s (T0 spikes n_est={it_sp_t0}, T1 spikes={it_sp_t1}, "
          f"T0+EB={it_eb_t0}, T1+EB={it_eb_t1})")
    print(
        f"  Train CV T0 Spikes (25)  : ROC={cv_sp_t0['roc_auc_mean']:.4f} | "
        f"PR={cv_sp_t0['pr_auc_mean']:.4f} | P@5%={cv_sp_t0['p_at_05_mean']*100:.1f}%"
    )
    print(
        f"  Train CV T0 + EB   (28)  : ROC={cv_eb_t0['roc_auc_mean']:.4f} | "
        f"PR={cv_eb_t0['pr_auc_mean']:.4f} | P@5%={cv_eb_t0['p_at_05_mean']*100:.1f}%"
    )
    print(
        f"  Train CV T1 Spikes (32)  : ROC={cv_sp_t1['roc_auc_mean']:.4f} | "
        f"PR={cv_sp_t1['pr_auc_mean']:.4f} | P@5%={cv_sp_t1['p_at_05_mean']*100:.1f}%"
    )
    print(
        f"  Train CV T1 + EB   (35)  : ROC={cv_eb_t1['roc_auc_mean']:.4f} | "
        f"PR={cv_eb_t1['pr_auc_mean']:.4f} | P@5%={cv_eb_t1['p_at_05_mean']*100:.1f}%"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, untouched) ---")
    print(_format_row("T0 + Spikes (25)", val_sp_t0))
    print(_format_row("T0 + Spikes+EB (28)", val_eb_t0))
    print(_format_row("T1 + Spikes (32)", val_sp_t1))
    print(_format_row("T1 + Spikes+EB (35)", val_eb_t1))
    print("\n--- HOLDOUT TEST (May-Oct 2018, untouched) ---")
    print(_format_row("T0 + Spikes (25)", test_sp_t0))
    print(_format_row("T0 + Spikes+EB (28)", test_eb_t0))
    print(_format_row("T1 + Spikes (32)", test_sp_t1))
    print(_format_row("T1 + Spikes+EB (35)", test_eb_t1))
    print(f"\n[exp05] Top T0+EB Gain: {_top_gain_features(m_eb_t0, f_eb_t0, 8)}")
    print(f"[exp05] Top T1+EB Gain: {_top_gain_features(m_eb_t1, f_eb_t1, 8)}")


if __name__ == "__main__":
    main()
