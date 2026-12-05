"""Round-2 Error Analysis on exp05a LightGBM (T1 + Live Spikes, 32 features) on Validation.

Strictly evaluates on `val.parquet` (Test 100% untouched):
1. Splits wrong predictions @ Top-10% into False Positives (FP) and False Negatives (FN).
2. Clusters FP and FN separately (KMeans, k=4) on standardized T1 features.
3. Tests 6 genuinely new, strictly `<= T1` real-time candidate signals inside each cluster
   to identify what can push Val ROC-AUC toward 0.75:
     - cand_dest_state_overdue_backlog_t1 (packages already past ETA & undelivered in dest state!)
     - cand_route_recent_30d_late_rate (30-day rolling corridor late rate, delivered < t)
     - cand_expected_delay_days (route_recent_30d_median_transit_days - remaining_eta_days!)
     - cand_zip3_recent_30d_late_rate (3-digit metro hub 30-day rolling late rate)
     - cand_seller_recent_30d_late_handoff_rate (seller 30-day carrier handoff SLA miss rate)
     - cand_product_past_bad_rate (past-only SKU bad-review rate, review_creation_date < t)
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
from src.contracts.feature_sets import T1_PRUNED_SPIKE_FEATURES, extract_feature_set
from src.data.splits import load_chronological_splits
from src.evaluation.metrics import top_k_metrics

CLUSTER_FEATURES: tuple[str, ...] = (
    "dispatch_pct_of_eta",
    "handoff_delay_pos_days",
    "carrier_dispatch_lag_days",
    "remaining_eta_days",
    "km_per_remaining_day",
    "promised_eta_days",
    "haversine_km",
    "total_price",
    "total_freight",
    "n_items",
    "is_multi_seller",
    "max_product_weight_g",
    "seller_orders_prev_7d",
    "seller_open_orders_at_t0",
)

NS_PER_30D: np.int64 = np.int64(30 * 86400 * 1_000_000_000)


def _rolling_30d_group_rate(
    keys: np.ndarray,
    event_ts_ns: np.ndarray,
    event_val: np.ndarray,
    query_ts_ns: np.ndarray,
    prior: float,
    strength_m: float,
) -> np.ndarray:
    """Strictly `[t - 30d, t)` rolling shrunk mean per entity group using completed events."""
    n = len(keys)
    out = np.full(n, prior, dtype=np.float64)
    valid_ev = ~np.isnan(event_val) & (event_ts_ns > 0)

    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_keys[j] == s_keys[i]:
            j += 1
        idx = order[i:j]
        ev_mask = valid_ev[idx]
        if ev_mask.any():
            e_ts = event_ts_ns[idx][ev_mask]
            e_val = event_val[idx][ev_mask]
            eo = np.argsort(e_ts, kind="mergesort")
            e_ts = e_ts[eo]
            e_cum = np.concatenate([[0.0], np.cumsum(e_val[eo])])

            q_ts = query_ts_ns[idx]
            hi = np.searchsorted(e_ts, q_ts, side="left")
            lo = np.searchsorted(e_ts, q_ts - NS_PER_30D, side="left")
            cnt = (hi - lo).astype(np.float64)
            s_val = e_cum[hi] - e_cum[lo]
            out[idx] = (s_val + strength_m * prior) / (cnt + strength_m)
        i = j
    return out


def _compute_round2_candidate_signals(
    train_sc: pd.DataFrame,
    val_sc: pd.DataFrame,
    staging_dir: Path,
) -> pd.DataFrame:
    """Compute 6 strictly `<= T1` real-time carrier/depot/SKU candidate signals on Val."""
    orders_stg = pd.read_parquet(staging_dir / "orders.parquet")[
        [
            "order_id",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
    ]
    customers_stg = pd.read_parquet(staging_dir / "customers.parquet")[
        ["customer_id", "customer_zip_code_prefix"]
    ]
    items_stg = pd.read_parquet(staging_dir / "order_items.parquet")
    primary_prod = (
        items_stg.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
        .drop_duplicates("order_id", keep="first")[["order_id", "product_id"]]
    )
    reviews_stg = (
        pd.read_parquet(staging_dir / "order_reviews.parquet")
        .groupby("order_id", as_index=False)
        .agg(review_ts=("review_creation_date", "min"))
    )

    comb = (
        pd.concat(
            [train_sc.assign(_is_val=False), val_sc.assign(_is_val=True)],
            ignore_index=True,
        )
        .merge(orders_stg, on="order_id", how="left", validate="1:1")
        .merge(customers_stg, on="customer_id", how="left", validate="many_to_one")
        .merge(primary_prod, on="order_id", how="left", validate="1:1")
        .merge(reviews_stg, on="order_id", how="left", validate="1:1")
    )

    t1_ns = comb["t1_cutoff_timestamp"].astype("datetime64[ns]").astype("int64").to_numpy()
    deliv_ts = comb["order_delivered_customer_date"]
    deliv_ns = np.where(
        deliv_ts.isna().to_numpy(),
        -1,
        deliv_ts.fillna(pd.Timestamp("1970-01-01"))
        .astype("datetime64[ns]")
        .astype("int64")
        .to_numpy(),
    )
    est_ns = (
        comb["order_estimated_delivery_date"].astype("datetime64[ns]").astype("int64").to_numpy()
    )
    rev_ts = comb["review_ts"]
    rev_ns = np.where(
        rev_ts.isna().to_numpy(),
        -1,
        rev_ts.fillna(pd.Timestamp("1970-01-01"))
        .astype("datetime64[ns]")
        .astype("int64")
        .to_numpy(),
    )

    tr_mask = ~comb["_is_val"].to_numpy()
    tr_late_prior = float(comb.loc[tr_mask, "y_late"].mean())
    tr_angry_prior = float(comb.loc[tr_mask, "y_angry"].mean())

    # Actual carrier transit days (strictly observed ONLY when delivered_customer_date < t1_ns)
    transit_days = (
        (comb["order_delivered_customer_date"] - comb["order_delivered_carrier_date"])
        .dt.total_seconds()
        .to_numpy(dtype=np.float64)
        / 86400.0
    )
    transit_days = np.where((transit_days >= 0.0) & (transit_days <= 120.0), transit_days, np.nan)
    tr_transit_prior = float(np.nanmedian(transit_days[tr_mask]))

    y_late_arr = comb["y_late"].to_numpy(dtype=np.float64)
    y_angry_arr = comb["y_angry"].to_numpy(dtype=np.float64)
    late_handoff_arr = (comb["handoff_delay_pos_days"].fillna(0.0) > 0.0).to_numpy(dtype=np.float64)

    # 1. 30-day rolling route corridor late rate (strictly delivered < t1)
    route_keys = comb["route_state_pair"].astype(str).to_numpy()
    comb["cand_route_recent_30d_late_rate"] = _rolling_30d_group_rate(
        route_keys, deliv_ns, y_late_arr, t1_ns, tr_late_prior, strength_m=15.0
    )

    # 2. Expected delay days = route 30-day rolling avg transit days - remaining_eta_days!
    route_transit_30d = _rolling_30d_group_rate(
        route_keys, deliv_ns, transit_days, t1_ns, tr_transit_prior, strength_m=15.0
    )
    comb["cand_expected_delay_days"] = route_transit_30d - comb["remaining_eta_days"].to_numpy(
        dtype=np.float64
    )

    # 3. 3-digit destination zip hub 30-day rolling late rate (strictly delivered < t1)
    zip3_keys = comb["customer_zip_code_prefix"].fillna("00000").astype(str).str[:3].to_numpy()
    comb["cand_zip3_recent_30d_late_rate"] = _rolling_30d_group_rate(
        zip3_keys, deliv_ns, y_late_arr, t1_ns, tr_late_prior, strength_m=15.0
    )

    # 4. Seller 30-day rolling carrier handoff SLA miss rate (strictly t1_prev < t1)
    sell_keys = comb["primary_seller_id"].fillna("__NONE__").astype(str).to_numpy()
    tr_lh_prior = float(late_handoff_arr[tr_mask].mean())
    comb["cand_seller_recent_30d_late_handoff"] = _rolling_30d_group_rate(
        sell_keys, t1_ns, late_handoff_arr, t1_ns, tr_lh_prior, strength_m=10.0
    )

    # 5. Destination state OVERDUE depot backlog at t1:
    #    prior orders with est_eta < t1 AND (undelivered OR delivered_customer_date > t1)
    state_keys = comb["customer_state"].astype(str).to_numpy()
    overdue_cnt = np.zeros(len(comb), dtype=np.float64)
    # Use a 45-day lookback window on est_eta so permanently canceled ancient orders don't pile up
    ns_45d = np.int64(45 * 86400 * 1_000_000_000)
    deliv_eff = np.where(deliv_ns < 0, np.iinfo(np.int64).max, deliv_ns)
    s_order = np.argsort(state_keys, kind="mergesort")
    s_sorted = state_keys[s_order]
    i = 0
    while i < len(comb):
        j = i + 1
        while j < len(comb) and s_sorted[j] == s_sorted[i]:
            j += 1
        idx = s_order[i:j]
        st_est = est_ns[idx]
        st_del = deliv_eff[idx]
        st_t1 = t1_ns[idx]
        eo = np.argsort(st_est, kind="mergesort")
        st_est_s = st_est[eo]
        st_del_s = st_del[eo]
        for pos_k, orig_i in enumerate(idx):
            q = st_t1[pos_k]
            hi = int(np.searchsorted(st_est_s, q, side="left"))
            lo = int(np.searchsorted(st_est_s, q - ns_45d, side="left"))
            if hi > lo:
                overdue_cnt[orig_i] = float(np.sum(st_del_s[lo:hi] > q))
        i = j
    comb["cand_dest_state_overdue_backlog"] = overdue_cnt

    # 6. Product (SKU) past-only bad review rate (strictly review_creation_date < t1)
    prod_keys = comb["product_id"].fillna("__NONE__").astype(str).to_numpy()
    prod_rate = np.full(len(comb), tr_angry_prior, dtype=np.float64)
    p_order = np.argsort(prod_keys, kind="mergesort")
    p_sorted = prod_keys[p_order]
    i = 0
    while i < len(comb):
        j = i + 1
        while j < len(comb) and p_sorted[j] == p_sorted[i]:
            j += 1
        if p_sorted[i] != "__NONE__":
            idx = p_order[i:j]
            valid_r = rev_ns[idx] > 0
            if valid_r.any():
                r_ts = rev_ns[idx][valid_r]
                r_y = y_angry_arr[idx][valid_r]
                ro = np.argsort(r_ts, kind="mergesort")
                r_ts = r_ts[ro]
                r_cum = np.concatenate([[0.0], np.cumsum(r_y[ro])])
                pos = np.searchsorted(r_ts, t1_ns[idx], side="left")
                prod_rate[idx] = (r_cum[pos] + 10.0 * tr_angry_prior) / (
                    pos.astype(np.float64) + 10.0
                )
        i = j
    comb["cand_product_past_bad_rate"] = prod_rate

    cand_cols = [c for c in comb.columns if c.startswith("cand_")]
    return comb.loc[comb["_is_val"], ["order_id", *cand_cols]].reset_index(drop=True)


def _cluster_errors(
    err_df: pd.DataFrame,
    full_val_df: pd.DataFrame,
    error_type: str,
    n_clusters: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster FP or FN rows via KMeans and summarize defining z-scores & outcomes."""
    feat_list = list(CLUSTER_FEATURES)
    x_std = StandardScaler().fit_transform(
        SimpleImputer(strategy="median").fit_transform(err_df[feat_list].astype("float64"))
    )
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(x_std)
    clustered = err_df.copy()
    clustered["cluster"] = labels

    val_means = full_val_df[feat_list].astype("float64").mean()
    val_stds = full_val_df[feat_list].astype("float64").std().replace(0.0, 1.0)

    profiles: list[dict[str, object]] = []
    for cid in range(n_clusters):
        sub = clustered.loc[clustered["cluster"] == cid]
        z_sc = ((sub[feat_list].astype("float64").mean() - val_means) / val_stds).dropna()
        top_z = z_sc.abs().sort_values(ascending=False).head(3)
        drivers = ", ".join(f"{k} ({z_sc[k]:+.2f}σ)" for k in top_z.index)
        profiles.append(
            {
                "error_type": error_type,
                "cluster": cid,
                "n_orders": len(sub),
                "share_pct": round(len(sub) / len(clustered) * 100.0, 1),
                "mean_p_hat": round(float(sub["p_hat"].mean()), 4),
                "y_late_pct": round(float(sub["y_late"].mean()) * 100.0, 1),
                "on_time_pct": round(float((1 - sub["y_late"]).mean()) * 100.0, 1),
                "top_route": str(sub["route_state_pair"].value_counts().index[0]),
                "mean_rem_eta_d": round(float(sub["remaining_eta_days"].mean()), 1),
                "defining_z_features": drivers,
            }
        )
    return clustered, pd.DataFrame(profiles).sort_values("n_orders", ascending=False)


def _rank_candidates_in_clusters(
    err_cl: pd.DataFrame,
    ref_df: pd.DataFrame,
    error_type: str,
    cand_cols: list[str],
) -> pd.DataFrame:
    """Rank the 6 new T1-legal candidate signals by AUC separating each error cluster vs ref."""
    rows: list[dict[str, object]] = []
    for cid, sub in err_cl.groupby("cluster"):
        comb = pd.concat([sub.assign(_e=1), ref_df.assign(_e=0)], ignore_index=True)
        y_bin = comb["_e"].to_numpy(dtype=np.int64)
        scores: list[tuple[str, float, float, float]] = []
        for col in cand_cols:
            s = comb[col].astype("float64")
            m = s.notna()
            if m.sum() < 20 or s.loc[m].nunique() < 2:
                continue
            auc = float(roc_auc_score(y_bin[m], s.loc[m]))
            sep = max(auc, 1.0 - auc)
            scores.append((col, sep, float(sub[col].mean()), float(ref_df[col].mean())))
        scores.sort(key=lambda t: t[1], reverse=True)
        b1_col, b1_auc, b1_em, b1_rm = scores[0]
        b2_col, b2_auc, _, _ = scores[1]
        b3_col, b3_auc, _, _ = scores[2]
        rows.append(
            {
                "error_type": error_type,
                "cluster": int(str(cid)),
                "n_errors": len(sub),
                "top_signal": f"{b1_col} ({b1_auc:.3f})",
                "err_mean": round(b1_em, 3),
                "ref_mean": round(b1_rm, 3),
                "second_signal": f"{b2_col} ({b2_auc:.3f})",
                "third_signal": f"{b3_col} ({b3_auc:.3f})",
            }
        )
    return pd.DataFrame(rows).sort_values(["error_type", "n_errors"], ascending=[True, False])


def _save_round2_plot(
    fp_prof: pd.DataFrame,
    fn_prof: pd.DataFrame,
    cand_global_aucs: list[tuple[str, float]],
    out_path: Path,
) -> None:
    """Save 2-panel Round-2 error cluster + new candidate signal AUC chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    fn_s = fn_prof.sort_values("n_orders", ascending=True)
    fn_labels = [
        f"FN-C{r['cluster']} (n={r['n_orders']})\n{r['top_route']} · rem={r['mean_rem_eta_d']:.0f}d"
        for _, r in fn_s.iterrows()
    ]
    n_late = fn_s["n_orders"] * (fn_s["y_late_pct"] / 100.0)
    n_on = fn_s["n_orders"] - n_late
    ax1.barh(fn_labels, n_late, color="#dc2626", alpha=0.88, label="Late / Undelivered")
    ax1.barh(fn_labels, n_on, left=n_late, color="#2563eb", alpha=0.82, label="On-Time Quality")
    ax1.set_title("Round-2 False Negatives (exp05a T1) by Cluster & Root Cause")
    ax1.set_xlabel("Missed Angry Orders on Val")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    names = [c[0].replace("cand_", "") for c in reversed(cand_global_aucs)]
    vals = [c[1] for c in reversed(cand_global_aucs)]
    ax2.barh(names, vals, color="#16a34a", alpha=0.88)
    ax2.axvline(0.50, color="#64748b", linestyle="--", linewidth=1.0)
    for i, v in enumerate(vals):
        ax2.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax2.set_xlim(0.45, max(0.76, max(vals) + 0.05))
    ax2.set_title("Univariate Val ROC-AUC of 6 New T1-Legal Candidate Signals")
    ax2.set_xlabel("Single-Feature ROC-AUC vs y_angry (Val, Mar-Apr 2018)")
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle(
        f"Round-2 Error Analysis (exp05a T1: FP={int(fp_prof['n_orders'].sum())}, "
        f"FN={int(fn_prof['n_orders'].sum())}) -> Path Toward 0.75 Val ROC",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Run Round-2 error clustering on exp05a T1 model (Val only)."""
    parser = argparse.ArgumentParser(description="Round-2 error clustering on exp05a T1.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/analysis_exp05_errors"))
    args = parser.parse_args(argv)

    splits = load_chronological_splits(args.splits_dir)
    model_t1, n_est, _, m_val, _ = _run_lgbm_pipeline(
        splits.train, splits.val, splits.test, T1_PRUNED_SPIKE_FEATURES, Checkpoint.T1, n_splits=5
    )

    tr_sc = splits.train.loc[splits.train["has_items"].astype(bool)].reset_index(drop=True)
    va_sc = splits.val.loc[splits.val["has_items"].astype(bool)].reset_index(drop=True)
    cat_cols = [c for c in T1_PRUNED_SPIKE_FEATURES if FEATURE_GLOSSARY[c].dtype == "string"]
    x_tr = extract_feature_set(tr_sc, T1_PRUNED_SPIKE_FEATURES, Checkpoint.T1)
    x_va = extract_feature_set(va_sc, T1_PRUNED_SPIKE_FEATURES, Checkpoint.T1)
    _, (x_va_c,) = _freeze_categories(x_tr, (x_va,), cat_cols)

    p_hat = np.asarray(model_t1.predict_proba(x_va_c), dtype=np.float64)[:, 1]
    y_val = va_sc["y_angry"].to_numpy(dtype=np.int64)
    thresh = top_k_metrics(y_val, p_hat, k_frac=0.10)["threshold"]

    cand_df = _compute_round2_candidate_signals(tr_sc, va_sc, args.staging_dir)
    cand_cols = [c for c in cand_df.columns if c.startswith("cand_")]
    val_eval = va_sc.merge(cand_df, on="order_id", how="left", validate="1:1")
    val_eval["p_hat"] = p_hat
    val_eval["y_pred"] = (p_hat >= thresh).astype(np.int64)

    tp_df = val_eval.loc[(val_eval["y_pred"] == 1) & (val_eval["y_angry"] == 1)]
    fp_df = val_eval.loc[(val_eval["y_pred"] == 1) & (val_eval["y_angry"] == 0)]
    fn_df = val_eval.loc[(val_eval["y_pred"] == 0) & (val_eval["y_angry"] == 1)]
    tn_df = val_eval.loc[(val_eval["y_pred"] == 0) & (val_eval["y_angry"] == 0)]

    fp_cl, fp_prof = _cluster_errors(fp_df, val_eval, "FP", n_clusters=4)
    fn_cl, fn_prof = _cluster_errors(fn_df, val_eval, "FN", n_clusters=4)

    sig_df = pd.concat(
        [
            _rank_candidates_in_clusters(fp_cl, tp_df, "FP", cand_cols),
            _rank_candidates_in_clusters(fn_cl, tn_df, "FN", cand_cols),
        ],
        ignore_index=True,
    )

    cand_global: list[tuple[str, float]] = []
    for col in cand_cols:
        auc = float(roc_auc_score(y_val, val_eval[col].astype("float64")))
        cand_global.append((col, max(auc, 1.0 - auc)))
    cand_global.sort(key=lambda t: t[1], reverse=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp_prof.to_csv(args.out_dir / "fp_clusters_profile.csv", index=False)
    fn_prof.to_csv(args.out_dir / "fn_clusters_profile.csv", index=False)
    sig_df.to_csv(args.out_dir / "candidate_signals_per_cluster.csv", index=False)
    _save_round2_plot(fp_prof, fn_prof, cand_global, args.out_dir / "round2_error_clusters.png")

    print(
        f"[round2-errors] exp05a T1 (32 feat, n_est={n_est}, Val ROC={m_val['roc_auc']:.4f}) "
        f"@ Top-10% (p*={thresh:.4f}): TP={len(tp_df)} | FP={len(fp_df)} | FN={len(fn_df)}"
    )
    print("\n=== ROUND-2 FP CLUSTERS ===")
    print(
        fp_prof[
            ["cluster", "n_orders", "share_pct", "mean_p_hat", "top_route", "defining_z_features"]
        ].to_string(index=False)
    )
    print("\n=== ROUND-2 FN CLUSTERS ===")
    print(
        fn_prof[
            [
                "cluster",
                "n_orders",
                "share_pct",
                "y_late_pct",
                "on_time_pct",
                "top_route",
                "defining_z_features",
            ]
        ].to_string(index=False)
    )
    print("\n=== TOP NEW T1-LEGAL CANDIDATE SIGNALS (GLOBAL VAL ROC-AUC) ===")
    for col, auc in cand_global:
        print(f"  {col:36s}: Val ROC-AUC = {auc:.4f}")
    print("\n=== PER-CLUSTER TOP CANDIDATE SIGNALS ===")
    print(sig_df.to_string(index=False))


if __name__ == "__main__":
    main()
