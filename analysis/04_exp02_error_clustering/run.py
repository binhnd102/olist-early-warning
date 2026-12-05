"""Error analysis of exp02 LightGBM (T1) on Validation (Mar-Apr 2018, Test untouched).

1. Scores Val with exp02 LGBM (T1) at the Top-10% Ops capacity threshold (p*).
2. Splits wrong answers into False Positives (FP) and False Negatives (FN).
3. Clusters FP and FN separately with KMeans (k=4) on standardized T1 features.
4. Inside each cluster, identifies (a) which current features fail to separate classes
   and (b) which candidate new signals (past-only seller/route/ratio features computed
   strictly from Train) DO separate errors from correct predictions -> FE insights!
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.exp02_lgbm_t0_t1.run import _freeze_categories, _run_lgbm_pipeline
from src.contracts.feature_glossary import FEATURE_GLOSSARY, Checkpoint
from src.contracts.feature_sets import T1_BASE_FEATURES, extract_feature_set
from src.data.splits import load_chronological_splits
from src.evaluation.metrics import top_k_metrics

CLUSTER_FEATURES: tuple[str, ...] = (
    "seller_handoff_delay_days",
    "carrier_dispatch_lag_days",
    "remaining_eta_days",
    "is_late_handoff",
    "is_missing_carrier_handoff",
    "promised_eta_days",
    "haversine_km",
    "is_cross_state",
    "total_price",
    "total_freight",
    "freight_to_price_ratio",
    "n_items",
    "is_multi_seller",
    "max_product_weight_g",
    "min_product_photos_qty",
)


def _compute_candidate_new_signals(
    train_sc: pd.DataFrame,
    val_sc: pd.DataFrame,
) -> pd.DataFrame:
    """Compute candidate next-phase features strictly from Train history & Val T0/T1 columns."""
    out = pd.DataFrame({"order_id": val_sc["order_id"]})

    # 1. Past-only Seller historical bad rate & late rate (learned strictly on Train!)
    tr_base_angry = float(train_sc["y_angry"].mean())
    tr_base_late = float(train_sc["y_late"].mean())
    seller_stats = train_sc.groupby("primary_seller_id", as_index=False).agg(
        s_n=("y_angry", "count"),
        s_bad=("y_angry", "sum"),
        s_late=("y_late", "sum"),
    )
    # Mild shrinkage (alpha=3, beta=17) strictly on Train to avoid 1/1 noise in diagnostics
    seller_stats["cand_seller_past_bad_rate"] = (seller_stats["s_bad"] + 3.0) / (
        seller_stats["s_n"] + 20.0
    )
    seller_stats["cand_seller_past_late_rate"] = (seller_stats["s_late"] + 2.2) / (
        seller_stats["s_n"] + 20.0
    )
    seller_stats["cand_seller_past_orders"] = seller_stats["s_n"].astype("float64")

    # 2. Past-only Route (seller_state -> customer_state) late & bad rates (Train ONLY)
    tr_route = train_sc["primary_seller_state"].astype(str) + "->" + train_sc["customer_state"]
    va_route = val_sc["primary_seller_state"].astype(str) + "->" + val_sc["customer_state"]
    route_stats = (
        pd.DataFrame(
            {"route": tr_route, "y_angry": train_sc["y_angry"], "y_late": train_sc["y_late"]}
        )
        .groupby("route", as_index=False)
        .agg(r_n=("y_angry", "count"), r_bad=("y_angry", "sum"), r_late=("y_late", "sum"))
    )
    route_stats["cand_route_past_bad_rate"] = (route_stats["r_bad"] + 5.0 * tr_base_angry) / (
        route_stats["r_n"] + 5.0
    )
    route_stats["cand_route_past_late_rate"] = (route_stats["r_late"] + 5.0 * tr_base_late) / (
        route_stats["r_n"] + 5.0
    )

    # 3. Seller 7-day rolling order surge strictly BEFORE purchase_ts (live spike candidate)
    comb = (
        pd.concat(
            [
                train_sc[["order_id", "primary_seller_id", "order_purchase_timestamp"]],
                val_sc[["order_id", "primary_seller_id", "order_purchase_timestamp"]],
            ],
            ignore_index=True,
        )
        .sort_values(["primary_seller_id", "order_purchase_timestamp", "order_id"])
        .reset_index(drop=True)
    )
    ts_ns = comb["order_purchase_timestamp"].astype("int64").to_numpy()
    sellers = comb["primary_seller_id"].astype(str).to_numpy()
    window_ns = np.int64(7 * 86400 * 1_000_000_000)
    orders_7d = np.zeros(len(comb), dtype=np.float64)
    start = 0
    for i in range(len(comb)):
        if i == 0 or sellers[i] != sellers[i - 1]:
            start = i
        while start < i and (ts_ns[i] - ts_ns[start]) > window_ns:
            start += 1
        orders_7d[i] = float(i - start)
    comb["cand_seller_orders_prev_7d"] = orders_7d

    # 4. Engineered T1 interaction ratios (available purely at T1!)
    safe_eta = val_sc["promised_eta_days"].clip(lower=1.0)
    safe_rem = val_sc["remaining_eta_days"].clip(lower=1.0)
    out["cand_dispatch_pct_of_eta"] = (
        val_sc["carrier_dispatch_lag_days"].fillna(0.0) / safe_eta
    ).astype("float64")
    out["cand_km_per_remaining_day"] = (
        val_sc["haversine_km"].fillna(val_sc["haversine_km"].median()) / safe_rem
    ).astype("float64")
    out["cand_handoff_delay_pos"] = val_sc["seller_handoff_delay_days"].clip(lower=0.0)

    merged = (
        out.merge(
            val_sc[["order_id", "primary_seller_id"]].assign(route=va_route),
            on="order_id",
            how="left",
        )
        .merge(
            seller_stats[
                [
                    "primary_seller_id",
                    "cand_seller_past_bad_rate",
                    "cand_seller_past_late_rate",
                    "cand_seller_past_orders",
                ]
            ],
            on="primary_seller_id",
            how="left",
        )
        .merge(
            route_stats[["route", "cand_route_past_bad_rate", "cand_route_past_late_rate"]],
            on="route",
            how="left",
        )
        .merge(comb[["order_id", "cand_seller_orders_prev_7d"]], on="order_id", how="left")
    )
    merged["cand_seller_past_bad_rate"] = merged["cand_seller_past_bad_rate"].fillna(tr_base_angry)
    merged["cand_seller_past_late_rate"] = merged["cand_seller_past_late_rate"].fillna(tr_base_late)
    merged["cand_seller_past_orders"] = merged["cand_seller_past_orders"].fillna(0.0)
    merged["cand_route_past_bad_rate"] = merged["cand_route_past_bad_rate"].fillna(tr_base_angry)
    merged["cand_route_past_late_rate"] = merged["cand_route_past_late_rate"].fillna(tr_base_late)
    return merged.drop(columns=["primary_seller_id", "route"])


def _cluster_error_subset(
    err_df: pd.DataFrame,
    full_val_df: pd.DataFrame,
    error_type: str,
    n_clusters: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster FP or FN rows via KMeans and profile top z-score features + outcome mix."""
    feat_list = list(CLUSTER_FEATURES)
    x_raw = err_df[feat_list].astype("float64")
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    x_std = scl.fit_transform(imp.fit_transform(x_raw))

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(x_std)
    clustered = err_df.copy()
    clustered["cluster"] = labels

    val_means = full_val_df[feat_list].astype("float64").mean()
    val_stds = full_val_df[feat_list].astype("float64").std().replace(0.0, 1.0)

    profiles: list[dict[str, object]] = []
    for cid in range(n_clusters):
        sub = clustered.loc[clustered["cluster"] == cid]
        z_scores = ((sub[feat_list].astype("float64").mean() - val_means) / val_stds).dropna()
        top_z = z_scores.abs().sort_values(ascending=False).head(3)
        drivers = ", ".join(f"{k} ({z_scores[k]:+.2f}σ)" for k in top_z.index)

        top_state = str(sub["customer_state"].value_counts().index[0])
        top_cat = str(sub["primary_category_en"].value_counts().index[0])
        profiles.append(
            {
                "error_type": error_type,
                "cluster": cid,
                "n_orders": len(sub),
                "share_of_errors_pct": round(len(sub) / len(clustered) * 100.0, 1),
                "mean_p_hat": round(float(sub["p_hat"].mean()), 4),
                "y_late_pct": round(float(sub["y_late"].mean()) * 100.0, 1),
                "on_time_pct": round(float((1 - sub["y_late"]).mean()) * 100.0, 1),
                "is_undelivered_pct": round(float(sub["is_undelivered"].mean()) * 100.0, 1),
                "late_handoff_pct": round(float(sub["is_late_handoff"].mean()) * 100.0, 1),
                "mean_dispatch_lag_d": round(float(sub["carrier_dispatch_lag_days"].mean()), 2),
                "mean_rem_eta_d": round(float(sub["remaining_eta_days"].mean()), 2),
                "mean_haversine_km": round(float(sub["haversine_km"].mean()), 0),
                "top_state": top_state,
                "top_category": top_cat,
                "defining_z_features": drivers,
            }
        )
    return clustered, pd.DataFrame(profiles).sort_values("n_orders", ascending=False)


def _rank_candidate_signals_per_cluster(
    err_clustered: pd.DataFrame,
    ref_df: pd.DataFrame,
    error_type: str,
    cand_cols: list[str],
    cur_num_cols: list[str],
) -> pd.DataFrame:
    """Compare each error cluster against its opposite-label counterpart (FN vs TN, FP vs TP)."""
    rows: list[dict[str, object]] = []
    for cid, sub in err_clustered.groupby("cluster"):
        # Label 1 = error cluster, Label 0 = reference correct group (TN for FN, TP for FP)
        comb = pd.concat(
            [sub.assign(_is_err=1), ref_df.assign(_is_err=0)],
            ignore_index=True,
        )
        y_bin = comb["_is_err"].to_numpy(dtype=np.int64)

        # Find weakest current feature (closest to 0.50 AUC -> fails to distinguish!)
        cur_aucs: dict[str, float] = {}
        for col in cur_num_cols:
            s = comb[col].astype("float64")
            m = s.notna()
            if m.sum() < 20 or s.loc[m].nunique() < 2:
                continue
            auc = float(roc_auc_score(y_bin[m], s.loc[m]))
            cur_aucs[col] = max(auc, 1.0 - auc)
        weakest_cur = sorted(cur_aucs.items(), key=lambda kv: kv[1])[:3]

        # Rank candidate NEW signals by how strongly they separate this error cluster from ref!
        cand_scores: list[tuple[str, float, float, float]] = []
        for col in cand_cols:
            s = comb[col].astype("float64")
            m = s.notna()
            if m.sum() < 20 or s.loc[m].nunique() < 2:
                continue
            auc = float(roc_auc_score(y_bin[m], s.loc[m]))
            sep_auc = max(auc, 1.0 - auc)
            err_mean = float(sub[col].astype("float64").mean())
            ref_mean = float(ref_df[col].astype("float64").mean())
            cand_scores.append((col, sep_auc, err_mean, ref_mean))
        cand_scores.sort(key=lambda t: t[1], reverse=True)

        best_col, best_auc, err_m, ref_m = cand_scores[0]
        second_col, second_auc, _, _ = cand_scores[1]
        rows.append(
            {
                "error_type": error_type,
                "cluster": int(str(cid)),
                "n_errors": len(sub),
                "comparison": f"{error_type} vs {'TN' if error_type == 'FN' else 'TP'}",
                "weakest_current_features": ", ".join(f"{k}({v:.2f})" for k, v in weakest_cur),
                "top_new_signal": best_col,
                "top_new_signal_auc": round(best_auc, 4),
                "err_cluster_mean": round(err_m, 4),
                "ref_group_mean": round(ref_m, 4),
                "second_new_signal": f"{second_col} ({second_auc:.3f})",
            }
        )
    return pd.DataFrame(rows).sort_values(["error_type", "n_errors"], ascending=[True, False])


def _save_error_plot(
    fp_prof: pd.DataFrame,
    fn_prof: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save 2-panel cluster composition chart (FP False Alarms vs FN Missed Angry Orders)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # Left: FP clusters by size & late_handoff_pct
    fp_s = fp_prof.sort_values("n_orders", ascending=True)
    fp_labels = [
        (
            f"FP-C{r['cluster']} (n={r['n_orders']})\n"
            f"{r['top_state']} · remETA={r['mean_rem_eta_d']:.0f}d"
        )
        for _, r in fp_s.iterrows()
    ]
    ax1.barh(fp_labels, fp_s["n_orders"], color="#f59e0b", alpha=0.88)
    for idx, (_, r) in enumerate(fp_s.iterrows()):
        ax1.text(
            float(r["n_orders"]) + 8,
            idx,
            f"p̂={r['mean_p_hat']:.2f} | lateHandoff={r['late_handoff_pct']:.0f}%",
            va="center",
            fontsize=8.5,
        )
    ax1.set_title("False Positives (Top-10% Flagged, Actually Happy)")
    ax1.set_xlabel("Number of Wrong Orders (Val)")
    ax1.set_xlim(0, float(fp_s["n_orders"].max()) * 1.48)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    # Right: FN clusters stacked by Late Delivery vs On-Time Quality Failure
    fn_s = fn_prof.sort_values("n_orders", ascending=True)
    fn_labels = [
        (
            f"FN-C{r['cluster']} (n={r['n_orders']})\n"
            f"{r['top_state']} · km={r['mean_haversine_km']:.0f}"
        )
        for _, r in fn_s.iterrows()
    ]
    n_late = fn_s["n_orders"] * (fn_s["y_late_pct"] / 100.0)
    n_ontime = fn_s["n_orders"] - n_late
    ax2.barh(fn_labels, n_late, color="#dc2626", alpha=0.88, label="Late / Undelivered (y_late=1)")
    ax2.barh(
        fn_labels,
        n_ontime,
        left=n_late,
        color="#2563eb",
        alpha=0.82,
        label="On-Time Quality Failure (y_late=0)",
    )
    ax2.set_title("False Negatives (Missed Angry Orders) by Root Cause")
    ax2.set_xlabel("Number of Missed Angry Orders (Val)")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle(
        "exp02 LightGBM (T1) Error Cluster Analysis on Validation (Mar-Apr 2018, K=10%)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Run exp02 T1 error clustering and candidate missing-signal diagnostics on Val."""
    parser = argparse.ArgumentParser(description="Cluster exp02 Val errors for FE insights.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/analysis_exp02_errors"))
    parser.add_argument("--k-frac", type=float, default=0.10)
    parser.add_argument("--n-clusters", type=int, default=4)
    args = parser.parse_args(argv)

    splits = load_chronological_splits(args.splits_dir)
    model_t1, n_est, _, _, _ = _run_lgbm_pipeline(
        splits.train, splits.val, splits.test, T1_BASE_FEATURES, Checkpoint.T1, n_splits=5
    )

    tr_sc = splits.train.loc[splits.train["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = splits.val.loc[splits.val["has_items"].astype(bool)].reset_index(drop=True)

    cat_cols = [c for c in T1_BASE_FEATURES if FEATURE_GLOSSARY[c].dtype == "string"]
    x_tr_raw = extract_feature_set(tr_sc, T1_BASE_FEATURES, Checkpoint.T1)
    x_va_raw = extract_feature_set(va_sc, T1_BASE_FEATURES, Checkpoint.T1)
    _, (x_va_cat,) = _freeze_categories(x_tr_raw, (x_va_raw,), cat_cols)

    p_hat = np.asarray(model_t1.predict_proba(x_va_cat), dtype=np.float64)[:, 1]
    y_val = va_sc["y_angry"].to_numpy(dtype=np.int64)
    k10 = top_k_metrics(y_val, p_hat, k_frac=args.k_frac)
    thresh = k10["threshold"]

    # Attach predictions + candidate new signals (strictly Train-derived or T1-legal!)
    cand_df = _compute_candidate_new_signals(tr_sc, va_sc)
    cand_cols = [c for c in cand_df.columns if c.startswith("cand_")]
    cur_num_cols = list(CLUSTER_FEATURES)

    val_eval = va_sc.merge(cand_df, on="order_id", how="left", validate="1:1")
    val_eval["p_hat"] = p_hat
    val_eval["y_pred"] = (p_hat >= thresh).astype(np.int64)

    tp_df = val_eval.loc[(val_eval["y_pred"] == 1) & (val_eval["y_angry"] == 1)]
    fp_df = val_eval.loc[(val_eval["y_pred"] == 1) & (val_eval["y_angry"] == 0)]
    fn_df = val_eval.loc[(val_eval["y_pred"] == 0) & (val_eval["y_angry"] == 1)]
    tn_df = val_eval.loc[(val_eval["y_pred"] == 0) & (val_eval["y_angry"] == 0)]

    fp_cl, fp_prof = _cluster_error_subset(fp_df, val_eval, "FP", n_clusters=args.n_clusters)
    fn_cl, fn_prof = _cluster_error_subset(fn_df, val_eval, "FN", n_clusters=args.n_clusters)

    fp_sig = _rank_candidate_signals_per_cluster(fp_cl, tp_df, "FP", cand_cols, cur_num_cols)
    fn_sig = _rank_candidate_signals_per_cluster(fn_cl, tn_df, "FN", cand_cols, cur_num_cols)
    sig_df = pd.concat([fp_sig, fn_sig], ignore_index=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp_prof.to_csv(args.out_dir / "fp_clusters_profile.csv", index=False)
    fn_prof.to_csv(args.out_dir / "fn_clusters_profile.csv", index=False)
    sig_df.to_csv(args.out_dir / "missing_signal_diagnostic.csv", index=False)
    _save_error_plot(fp_prof, fn_prof, args.out_dir / "error_clusters_summary.png")

    print(
        f"[error-analysis] exp02 LGBM T1 (n_est={n_est}) on Val (n={len(val_eval):,}) "
        f"@ Top-{int(args.k_frac*100)}% (p*={thresh:.4f}):"
    )
    print(
        f"  TP={len(tp_df):,} | FP={len(fp_df):,} | FN={len(fn_df):,} | TN={len(tn_df):,} "
        f"| Total Wrong={len(fp_df)+len(fn_df):,}"
    )
    print("\n=== FALSE POSITIVE CLUSTERS (Flagged in Top 10%, Actually Happy) ===")
    print(
        fp_prof[
            [
                "cluster",
                "n_orders",
                "share_of_errors_pct",
                "mean_p_hat",
                "late_handoff_pct",
                "mean_rem_eta_d",
                "top_state",
                "defining_z_features",
            ]
        ].to_string(index=False)
    )
    print("\n=== FALSE NEGATIVE CLUSTERS (Missed Angry Orders) ===")
    print(
        fn_prof[
            [
                "cluster",
                "n_orders",
                "share_of_errors_pct",
                "mean_p_hat",
                "y_late_pct",
                "on_time_pct",
                "top_state",
                "defining_z_features",
            ]
        ].to_string(index=False)
    )
    print("\n=== PER-CLUSTER WEAK CURRENT SIGNALS vs TOP CANDIDATE NEW SIGNALS ===")
    print(
        sig_df[
            [
                "error_type",
                "cluster",
                "n_errors",
                "top_new_signal",
                "top_new_signal_auc",
                "err_cluster_mean",
                "ref_group_mean",
                "second_new_signal",
            ]
        ].to_string(index=False)
    )
    print(f"\n[error-analysis] Saved CSVs & plot to {args.out_dir}")


if __name__ == "__main__":
    main()
