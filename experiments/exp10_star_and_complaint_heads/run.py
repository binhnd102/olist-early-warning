"""Experiment 10: 5-Class Star Rating Head (#2) + Comment Complaint-Topic Heads (#1).

Strictly uses review comments & star ratings ONLY as training labels on `train.parquet`
(zero T2 inputs in X; Val & Test remain 100% untouched during fit):
  - A. 5-Class Star Rating LGBM -> outputs P(1★) + P(2★)
  - B. 7-Label Multi-Label MLP jointly trained on:
       [y_angry, y_late, y_severe_late, y_on_time_angry,
        y_cmp_delivery, y_cmp_missing_wrong, y_cmp_quality_defect]
  - C. Ensemble (50% exp08 3-State TotalProb + 30% 5-Star LGBM + 20% 7-Label MLP)
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from experiments.exp02_lgbm_t0_t1.run import _format_row, _freeze_categories
from experiments.exp08_severity_3state_decomp.run import (
    _build_severity_labels,
    _run_3state_total_prob,
)
from experiments.exp09_mlp_multilabel.run import (
    _build_multilabel_matrix,
    _prepare_nn_features,
    _run_mlp_cv_and_refit,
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

RE_DELIVERY = re.compile(r"atras|demor|nao cheg|correio|entrega|prazo|nunca cheg|extrav")
RE_MISSING_WRONG = re.compile(
    r"falt|errad|diferent|incomplet|veio so|so veio|outro produto|nao veio|trocad"
)
RE_QUALITY_DEFECT = re.compile(
    r"quebr|defeit|pessim|ruim|horrivel|estrag|danific|frac[oa]|fals|lixo|nao funciona"
)


def _strip_accents_lower(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _build_complaint_topic_labels(
    df: pd.DataFrame,
    reviews_stg: pd.DataFrame,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Training-only weak labels from Portuguese review comments for complaint root causes."""
    rev = reviews_stg[["order_id", "review_comment_title", "review_comment_message"]].copy()
    rev["full_text"] = (
        rev["review_comment_title"].fillna("").astype(str)
        + " "
        + rev["review_comment_message"].fillna("").astype(str)
    )
    agg_txt = rev.groupby("order_id", as_index=False)["full_text"].agg(" ".join)
    merged = df[["order_id", "y_angry"]].merge(agg_txt, on="order_id", how="left", validate="1:1")
    clean = merged["full_text"].fillna("").astype(str).map(_strip_accents_lower)
    is_angry = merged["y_angry"].to_numpy(dtype=np.int64) == 1

    y_deliv = (clean.str.contains(RE_DELIVERY, regex=True).to_numpy() & is_angry).astype(np.int64)
    y_miss = (clean.str.contains(RE_MISSING_WRONG, regex=True).to_numpy() & is_angry).astype(
        np.int64
    )
    y_qual = (clean.str.contains(RE_QUALITY_DEFECT, regex=True).to_numpy() & is_angry).astype(
        np.int64
    )
    return y_deliv, y_miss, y_qual


def _build_5star_labels(df: pd.DataFrame) -> NDArray[np.int64]:
    """Map min_review_score (1..5) to 0..4; unreviewed angry/canceled orders map to 0 (1★)."""
    scores = df["min_review_score"].to_numpy(dtype=np.float64)
    y_angry = df["y_angry"].to_numpy(dtype=np.int64)
    cls = np.where(np.isnan(scores), np.where(y_angry == 1, 0, 4), np.clip(scores - 1.0, 0.0, 4.0))
    return cls.astype(np.int64)


def _make_5star_lgbm(n_estimators: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=5,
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


def _run_5star_lgbm(
    tr_df: pd.DataFrame,
    x_tr: pd.DataFrame,
    y_tr_5star: NDArray[np.int64],
    y_tr_angry: NDArray[np.int64],
    x_va: pd.DataFrame,
    y_va_angry: NDArray[np.int64],
    x_te: pd.DataFrame,
    y_te_angry: NDArray[np.int64],
    cat_cols: list[str],
    n_splits: int = 5,
) -> tuple[CVSummary, SplitMetrics, SplitMetrics, NDArray[np.float64], NDArray[np.float64], int]:
    """Train 5-class star LGBM via 5-fold Train CV, output P(1★) + P(2★)."""
    fold_metrics: list[SplitMetrics] = []
    fold_iters: list[int] = []
    for tr_idx, va_idx in iter_temporal_folds(tr_df, n_splits=n_splits):
        x_f_tr, (x_f_va,) = _freeze_categories(x_tr.iloc[tr_idx], (x_tr.iloc[va_idx],), cat_cols)
        fm = _make_5star_lgbm(1000)
        fm.fit(
            x_f_tr,
            y_tr_5star[tr_idx],
            eval_X=x_f_va,
            eval_y=y_tr_5star[va_idx],
            eval_metric="multi_logloss",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        fold_iters.append(max(25, int(fm.best_iteration_ or 100)))
        p5 = np.asarray(fm.predict_proba(x_f_va), dtype=np.float64)
        p_angry_fold = np.clip(p5[:, 0] + p5[:, 1], 0.0, 1.0)
        fold_metrics.append(evaluate_predictions(y_tr_angry[va_idx], p_angry_fold))

    cv_summary = summarize_cv_folds(fold_metrics)
    chosen_n = int(round(float(np.median(fold_iters))))

    x_tr_f, (x_va_f, x_te_f) = _freeze_categories(x_tr, (x_va, x_te), cat_cols)
    final_m = _make_5star_lgbm(chosen_n)
    final_m.fit(x_tr_f, y_tr_5star, categorical_feature=cat_cols)

    p5_va = np.asarray(final_m.predict_proba(x_va_f), dtype=np.float64)
    p5_te = np.asarray(final_m.predict_proba(x_te_f), dtype=np.float64)
    p_va = np.clip(p5_va[:, 0] + p5_va[:, 1], 0.0, 1.0)
    p_te = np.clip(p5_te[:, 0] + p5_te[:, 1], 0.0, 1.0)
    return (
        cv_summary,
        evaluate_predictions(y_va_angry, p_va),
        evaluate_predictions(y_te_angry, p_te),
        p_va,
        p_te,
        chosen_n,
    )


def main(argv: list[str] | None = None) -> None:
    """Run exp10 benchmarking 5-star LGBM (#2), 7-label complaint MLP (#1), and ensemble."""
    parser = argparse.ArgumentParser(description="Exp10: 5-Star LGBM + 7-Label Complaint MLP.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp10_star_and_complaint_heads"),
    )
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    orders_stg = pd.read_parquet(args.staging_dir / "orders.parquet")
    reviews_stg = pd.read_parquet(args.staging_dir / "order_reviews.parquet")
    sha = get_git_sha()

    tr_sc = splits.train.loc[splits.train["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = splits.val.loc[splits.val["has_items"].astype(bool)].reset_index(drop=True)
    te_sc = splits.test.loc[splits.test["has_items"].astype(bool)].reset_index(drop=True)
    tr_c, va_c, te_c = attach_realtime_carrier_to_splits(tr_sc, va_sc, te_sc, args.staging_dir)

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

    y_tr_angry = tr_c["y_angry"].to_numpy(dtype=np.int64)
    y_va_angry = va_c["y_angry"].to_numpy(dtype=np.int64)
    y_te_angry = te_c["y_angry"].to_numpy(dtype=np.int64)
    y_tr_5star = _build_5star_labels(tr_c)

    # A. 5-Class Star Rating LGBM -> P(1★) + P(2★)
    cv_5s, val_5s, test_5s, p_va_5s, p_te_5s, it_5s = _run_5star_lgbm(
        tr_c,
        x_tr_lgb,
        y_tr_5star,
        y_tr_angry,
        x_va_lgb,
        y_va_angry,
        x_te_lgb,
        y_te_angry,
        cat_cols,
        args.n_splits,
    )

    # B. 7-Label Multi-Label MLP (+ 3 comment-tagged complaint topic heads on Train ONLY!)
    y_tr_4 = _build_multilabel_matrix(tr_c, orders_stg)
    y_deliv, y_miss, y_qual = _build_complaint_topic_labels(tr_c, reviews_stg)
    y_tr_7 = np.column_stack([y_tr_4, y_deliv, y_miss, y_qual])

    x_tr_nn = _prepare_nn_features(tr_c)
    x_va_nn = _prepare_nn_features(va_c)
    x_te_nn = _prepare_nn_features(te_c)

    cv_mlp7, val_mlp7, test_mlp7, p_va_mlp7, p_te_mlp7 = _run_mlp_cv_and_refit(
        tr_c,
        x_tr_nn,
        y_tr_7,
        y_tr_angry,
        x_va_nn,
        y_va_angry,
        x_te_nn,
        y_te_angry,
        multilabel=True,
        n_splits=args.n_splits,
    )

    # C. Combined Ensemble: 50% exp08 3-State TotalProb + 30% 5-Star LGBM + 20% 7-Label MLP
    s_tr = _build_severity_labels(tr_c, orders_stg)
    _, _, _, p_va_3s, p_te_3s, _ = _run_3state_total_prob(
        tr_c, x_tr_lgb, y_tr_angry, s_tr, x_va_lgb, y_va_angry, x_te_lgb, y_te_angry, cat_cols, 5
    )
    p_va_ens = 0.50 * p_va_3s + 0.30 * p_va_5s + 0.20 * p_va_mlp7
    p_te_ens = 0.50 * p_te_3s + 0.30 * p_te_5s + 0.20 * p_te_mlp7
    val_ens = evaluate_predictions(y_va_angry, p_va_ens)
    test_ens = evaluate_predictions(y_te_angry, p_te_ens)
    elapsed = time.perf_counter() - t0_clock

    features = (*T1_ROUND2_PRUNED_BASE, *REALTIME_CARRIER_COLS)
    result: ExperimentResult = {
        "experiment": "exp10_star_and_complaint_heads",
        "model_family": f"5StarLGBM(n={it_5s}) + 7LabelComplaintMLP + 3StateTotalProb",
        "checkpoint": Checkpoint.T1.value,
        "cohort_filter": "has_items == True",
        "n_features": len(features),
        "features": list(features),
        "git_sha": sha,
        "train_cv": cv_5s,
        "val": val_5s,
        "test": test_5s,
        "notes": (
            f"Train complaint counts: delivery={int(y_deliv.sum())}, "
            f"missing_wrong={int(y_miss.sum())}, quality_defect={int(y_qual.sum())} | "
            f"7-Label MLP Val ROC={val_mlp7['roc_auc']:.4f}, PR={val_mlp7['pr_auc']:.4f} | "
            f"50/30/20 Ensemble Val ROC={val_ens['roc_auc']:.4f}, PR={val_ens['pr_auc']:.4f} | "
            f"Test ROC={test_ens['roc_auc']:.4f}, PR={test_ens['pr_auc']:.4f}"
        ),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")

    print(
        f"[exp10] Finished in {elapsed:.2f}s | Train comment labels: "
        f"delivery={int(y_deliv.sum()):,}, missing/wrong={int(y_miss.sum()):,}, "
        f"quality/defect={int(y_qual.sum()):,}"
    )
    print(
        f"  Train 5-fold CV 5-Star LGBM (n={it_5s}): ROC={cv_5s['roc_auc_mean']:.4f} "
        f"(+/- {cv_5s['roc_auc_std']:.4f}) | PR={cv_5s['pr_auc_mean']:.4f}"
    )
    print(
        f"  Train 5-fold CV 7-Label MLP          : ROC={cv_mlp7['roc_auc_mean']:.4f} "
        f"(+/- {cv_mlp7['roc_auc_std']:.4f}) | PR={cv_mlp7['pr_auc_mean']:.4f}"
    )
    print("\n--- VALIDATION (Mar-Apr 2018, untouched) ---")
    print(_format_row("A. 5-Star LGBM", val_5s))
    print(_format_row("B. 7-Label MLP", val_mlp7))
    print(_format_row("C. 50/30/20 Blend", val_ens))
    print("\n--- HOLDOUT TEST (May-Oct 2018, untouched) ---")
    print(_format_row("A. 5-Star LGBM", test_5s))
    print(_format_row("B. 7-Label MLP", test_mlp7))
    print(_format_row("C. 50/30/20 Blend", test_ens))


if __name__ == "__main__":
    main()
