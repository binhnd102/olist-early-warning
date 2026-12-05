"""Exploratory diagnostics on Train split: mart feature distributions & target correlations.

Strictly reads `data/mart/splits/train.parquet` (never peeks at Val or Holdout Test).
Writes CSV tables and a summary figure to `output/analysis_mart_features/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, skew, spearmanr
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.contracts.feature_glossary import FEATURE_GLOSSARY, Checkpoint, select_features


def compute_cramers_v(cat_series: pd.Series[str], target: pd.Series[int]) -> float:
    """Bias-free Cramér's V association between a categorical column and a binary target."""
    table = pd.crosstab(cat_series.fillna("MISSING"), target)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    chi2 = float(chi2_contingency(table)[0])
    n = float(table.to_numpy().sum())
    min_dim = min(table.shape) - 1
    if n <= 0.0 or min_dim <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * min_dim)))


def build_distribution_table(x_df: pd.DataFrame) -> pd.DataFrame:
    """Compute distribution & missingness summary for all T0/T1 mart features."""
    rows: list[dict[str, object]] = []
    for col in x_df.columns:
        spec = FEATURE_GLOSSARY[col]
        s = x_df[col]
        null_pct = float(s.isna().mean() * 100.0)
        n_unique = int(s.nunique(dropna=True))

        if spec.dtype in ("float64", "int64"):
            num = s.dropna().astype("float64")
            rows.append(
                {
                    "feature": col,
                    "checkpoint": spec.checkpoint.value,
                    "dtype": spec.dtype,
                    "null_pct": round(null_pct, 2),
                    "n_unique": n_unique,
                    "mean": round(float(num.mean()), 4),
                    "std": round(float(num.std()), 4),
                    "min": round(float(num.min()), 4),
                    "p25": round(float(num.quantile(0.25)), 4),
                    "p50": round(float(num.quantile(0.50)), 4),
                    "p75": round(float(num.quantile(0.75)), 4),
                    "p99": round(float(num.quantile(0.99)), 4),
                    "max": round(float(num.max()), 4),
                    "skew": round(float(skew(num.to_numpy(dtype="float64"))), 3),
                    "top_value": "",
                    "top_share_pct": np.nan,
                }
            )
        elif spec.dtype == "bool":
            true_rate = float(s.astype("float64").mean())
            rows.append(
                {
                    "feature": col,
                    "checkpoint": spec.checkpoint.value,
                    "dtype": spec.dtype,
                    "null_pct": round(null_pct, 2),
                    "n_unique": n_unique,
                    "mean": round(true_rate, 4),
                    "std": round(float(s.astype("float64").std()), 4),
                    "min": 0.0,
                    "p25": np.nan,
                    "p50": np.nan,
                    "p75": np.nan,
                    "p99": np.nan,
                    "max": 1.0,
                    "skew": np.nan,
                    "top_value": "True" if true_rate >= 0.5 else "False",
                    "top_share_pct": round(max(true_rate, 1.0 - true_rate) * 100.0, 2),
                }
            )
        else:
            vc = s.astype(str).value_counts(dropna=False)
            top_val = str(vc.index[0]) if not vc.empty else ""
            top_pct = float(vc.iloc[0] / len(s) * 100.0) if not vc.empty else 0.0
            rows.append(
                {
                    "feature": col,
                    "checkpoint": spec.checkpoint.value,
                    "dtype": spec.dtype,
                    "null_pct": round(null_pct, 2),
                    "n_unique": n_unique,
                    "mean": np.nan,
                    "std": np.nan,
                    "min": np.nan,
                    "p25": np.nan,
                    "p50": np.nan,
                    "p75": np.nan,
                    "p99": np.nan,
                    "max": np.nan,
                    "skew": np.nan,
                    "top_value": top_val,
                    "top_share_pct": round(top_pct, 2),
                }
            )
    return pd.DataFrame(rows)


def build_correlation_table(
    x_df: pd.DataFrame,
    y_angry: pd.Series[int],
    y_late: pd.Series[int],
) -> pd.DataFrame:
    """Compute target correlations (Pearson, Spearman, Univariate AUC, Cramér's V) on Train."""
    rows: list[dict[str, object]] = []
    for col in x_df.columns:
        spec = FEATURE_GLOSSARY[col]
        s = x_df[col]

        if spec.dtype in ("float64", "int64", "bool"):
            num = s.astype("float64")
            mask = num.notna()
            x_valid = num.loc[mask]
            ya_valid = y_angry.loc[mask]
            yl_valid = y_late.loc[mask]

            pearson_angry = float(x_valid.corr(ya_valid.astype("float64")))
            pearson_late = float(x_valid.corr(yl_valid.astype("float64")))
            spear_angry = float(spearmanr(x_valid, ya_valid).statistic)
            spear_late = float(spearmanr(x_valid, yl_valid).statistic)

            raw_auc = float(roc_auc_score(ya_valid, x_valid))
            univariate_auc = max(raw_auc, 1.0 - raw_auc)

            true_angry_pct = np.nan
            false_angry_pct = np.nan
            if spec.dtype == "bool":
                true_mask = s.astype(bool)
                true_angry_pct = round(float(y_angry.loc[true_mask].mean()) * 100.0, 2)
                false_angry_pct = round(float(y_angry.loc[~true_mask].mean()) * 100.0, 2)

            rows.append(
                {
                    "feature": col,
                    "checkpoint": spec.checkpoint.value,
                    "dtype": spec.dtype,
                    "pearson_y_angry": round(pearson_angry, 4),
                    "spearman_y_angry": round(spear_angry, 4),
                    "abs_spearman_y_angry": round(abs(spear_angry), 4),
                    "univariate_auc_y_angry": round(univariate_auc, 4),
                    "pearson_y_late": round(pearson_late, 4),
                    "spearman_y_late": round(spear_late, 4),
                    "cramers_v_y_angry": np.nan,
                    "cramers_v_y_late": np.nan,
                    "true_y_angry_pct": true_angry_pct,
                    "false_y_angry_pct": false_angry_pct,
                }
            )
        else:
            cv_angry = compute_cramers_v(s.astype(str), y_angry)
            cv_late = compute_cramers_v(s.astype(str), y_late)
            rows.append(
                {
                    "feature": col,
                    "checkpoint": spec.checkpoint.value,
                    "dtype": spec.dtype,
                    "pearson_y_angry": np.nan,
                    "spearman_y_angry": np.nan,
                    "abs_spearman_y_angry": np.nan,
                    "univariate_auc_y_angry": np.nan,
                    "pearson_y_late": np.nan,
                    "spearman_y_late": np.nan,
                    "cramers_v_y_angry": round(cv_angry, 4),
                    "cramers_v_y_late": round(cv_late, 4),
                    "true_y_angry_pct": np.nan,
                    "false_y_angry_pct": np.nan,
                }
            )

    corr_df = pd.DataFrame(rows)
    corr_df["_sort_key"] = corr_df["abs_spearman_y_angry"].fillna(corr_df["cramers_v_y_angry"])
    return corr_df.sort_values("_sort_key", ascending=False).drop(columns=["_sort_key"])


def build_categorical_risk_table(
    x_df: pd.DataFrame,
    y_angry: pd.Series[int],
    min_support: int = 150,
) -> pd.DataFrame:
    """Summarize high- and low-risk categorical values with at least `min_support` train rows."""
    cat_cols = [c for c in x_df.columns if FEATURE_GLOSSARY[c].dtype == "string"]
    frames: list[pd.DataFrame] = []
    for col in cat_cols:
        tmp = pd.DataFrame({"value": x_df[col].astype(str), "y_angry": y_angry})
        agg = tmp.groupby("value", as_index=False).agg(
            n_orders=("y_angry", "count"),
            y_angry_rate=("y_angry", "mean"),
        )
        agg = agg.loc[agg["n_orders"] >= min_support].copy()
        agg["feature"] = col
        agg["y_angry_pct"] = (agg["y_angry_rate"] * 100.0).round(2)
        frames.append(agg[["feature", "value", "n_orders", "y_angry_pct"]])
    if not frames:
        return pd.DataFrame(columns=["feature", "value", "n_orders", "y_angry_pct"])
    return pd.concat(frames, ignore_index=True).sort_values(
        ["feature", "y_angry_pct"], ascending=[True, False]
    )


def save_diagnostic_plot(
    corr_df: pd.DataFrame,
    base_angry_pct: float,
    out_path: Path,
) -> None:
    """Save 2-panel summary plot: top Spearman correlations + boolean risk lifts."""
    num_corr = corr_df.dropna(subset=["spearman_y_angry"]).head(15).iloc[::-1]
    bool_corr = corr_df.dropna(subset=["true_y_angry_pct"]).sort_values(
        "true_y_angry_pct", ascending=True
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))

    colors1 = [
        "#2563eb" if cp == Checkpoint.T1.value else "#16a34a" for cp in num_corr["checkpoint"]
    ]
    ax1.barh(num_corr["feature"], num_corr["spearman_y_angry"], color=colors1, alpha=0.88)
    ax1.axvline(0.0, color="#64748b", linewidth=1.0)
    ax1.set_title("Top-15 Features by |Spearman rho| vs. y_angry (Train)")
    ax1.set_xlabel("Spearman Rank Correlation (green=T0, blue=T1)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    y_pos = np.arange(len(bool_corr))
    ax2.barh(
        y_pos + 0.18,
        bool_corr["true_y_angry_pct"],
        height=0.34,
        label="Flag = True",
        color="#dc2626",
        alpha=0.88,
    )
    ax2.barh(
        y_pos - 0.18,
        bool_corr["false_y_angry_pct"],
        height=0.34,
        label="Flag = False",
        color="#94a3b8",
        alpha=0.85,
    )
    ax2.axvline(
        base_angry_pct,
        color="#0f172a",
        linestyle="--",
        linewidth=1.2,
        label=f"Train Base ({base_angry_pct:.1f}%)",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(bool_corr["feature"])
    ax2.set_xlabel("y_angry Rate (%)")
    ax2.set_title("Boolean Flags: y_angry Rate When True vs. False (Train)")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


TOP_CONTINUOUS_FEATURES: tuple[str, ...] = (
    "carrier_dispatch_lag_days",
    "total_freight",
    "seller_handoff_delay_days",
    "remaining_eta_days",
    "payment_total_value",
    "total_price",
    "promised_eta_days",
    "haversine_km",
)


def build_and_plot_univariate_top_features(
    train_df: pd.DataFrame,
    out_plot_path: Path,
    out_bins_csv: Path,
    features: tuple[str, ...] = TOP_CONTINUOUS_FEATURES,
) -> pd.DataFrame:
    """Plot overlaid y_angry=0/1 distributions + decile risk curves for top continuous features."""
    scoped = train_df.loc[train_df["has_items"].astype(bool)].copy()
    y = scoped["y_angry"].astype("int64")
    base_pct = float(y.mean()) * 100.0

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2))
    bin_rows: list[dict[str, object]] = []

    for ax, col in zip(axes.ravel(), features, strict=True):
        s = scoped[col].astype("float64")
        valid_mask = s.notna()
        x_val = s.loc[valid_mask]
        y_val = y.loc[valid_mask]

        lo = float(x_val.quantile(0.01))
        hi = float(x_val.quantile(0.99))
        clipped = x_val.clip(lower=lo, upper=hi)

        # Overlaid normalized distributions (y=0 vs y=1)
        bins = np.linspace(lo, hi, 28)
        ax.hist(
            clipped.loc[y_val == 0],
            bins=bins,
            density=True,
            alpha=0.42,
            color="#64748b",
            label="y_angry = 0",
        )
        ax.hist(
            clipped.loc[y_val == 1],
            bins=bins,
            density=True,
            alpha=0.52,
            color="#dc2626",
            label="y_angry = 1",
        )

        # Decile-binned y_angry rate curve on secondary y-axis
        q_bins = pd.qcut(x_val, q=8, duplicates="drop")
        grp = (
            pd.DataFrame({"x": x_val, "y": y_val, "bin": q_bins})
            .groupby("bin", observed=True)
            .agg(
                bin_median=("x", "median"),
                n_orders=("y", "count"),
                y_angry_pct=("y", lambda v: float(v.mean()) * 100.0),
            )
            .reset_index()
        )
        for _, row in grp.iterrows():
            bin_rows.append(
                {
                    "feature": col,
                    "checkpoint": FEATURE_GLOSSARY[col].checkpoint.value,
                    "bin_range": str(row["bin"]),
                    "bin_median": round(float(row["bin_median"]), 3),
                    "n_orders": int(row["n_orders"]),
                    "y_angry_pct": round(float(row["y_angry_pct"]), 2),
                }
            )

        ax2 = ax.twinx()
        plot_x = grp["bin_median"].clip(lower=lo, upper=hi)
        ax2.plot(
            plot_x,
            grp["y_angry_pct"],
            color="#0f172a",
            marker="o",
            markersize=3.8,
            linewidth=1.8,
            label="y_angry % (8-quantile)",
        )
        ax2.axhline(base_pct, color="#0f172a", linestyle=":", linewidth=1.0, alpha=0.6)
        ax2.set_ylim(0.0, max(45.0, float(grp["y_angry_pct"].max()) * 1.18))
        ax2.tick_params(axis="y", labelsize=8)

        cp_tag = "T1" if FEATURE_GLOSSARY[col].checkpoint == Checkpoint.T1 else "T0"
        ax.set_title(f"[{cp_tag}] {col}", fontsize=10, fontweight="bold")
        ax.set_xlabel(f"p1..p99 ({lo:.1f} to {hi:.1f})", fontsize=8.5)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.25)

    axes[0, 0].set_ylabel("Density", fontsize=9)
    axes[1, 0].set_ylabel("Density", fontsize=9)
    axes[0, 0].legend(loc="upper right", fontsize=7.5)
    fig.suptitle(
        f"Univariate Distributions (y_angry=0 vs 1) & Quantile Risk Curves "
        f"(Train, has_items=True, base={base_pct:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot_path, dpi=150)
    plt.close(fig)

    bins_df = pd.DataFrame(bin_rows)
    bins_df.to_csv(out_bins_csv, index=False)
    return bins_df


def main(argv: list[str] | None = None) -> None:
    """Run mart feature distribution and target-correlation diagnostics on Train split."""
    parser = argparse.ArgumentParser(description="Analyze mart feature distributions & signal.")
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path("data/mart/splits/train.parquet"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/analysis_mart_features"),
    )
    args = parser.parse_args(argv)

    train_df = pd.read_parquet(args.train_path)
    x_train = select_features(train_df, max_checkpoint=Checkpoint.T1)
    y_angry = train_df["y_angry"].astype("int64")
    y_late = train_df["y_late"].astype("int64")
    base_angry_pct = float(y_angry.mean()) * 100.0

    dist_df = build_distribution_table(x_train)
    corr_df = build_correlation_table(x_train, y_angry=y_angry, y_late=y_late)
    cat_df = build_categorical_risk_table(x_train, y_angry=y_angry)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dist_df.to_csv(args.out_dir / "feature_distributions.csv", index=False)
    corr_df.to_csv(args.out_dir / "feature_target_correlations.csv", index=False)
    cat_df.to_csv(args.out_dir / "categorical_risk_breakdown.csv", index=False)
    save_diagnostic_plot(
        corr_df=corr_df,
        base_angry_pct=base_angry_pct,
        out_path=args.out_dir / "mart_feature_analysis.png",
    )
    bins_df = build_and_plot_univariate_top_features(
        train_df=train_df,
        out_plot_path=args.out_dir / "top_features_univariate.png",
        out_bins_csv=args.out_dir / "top_features_univariate_bins.csv",
    )

    print(
        f"[analysis] Train rows={len(train_df):,} | features={x_train.shape[1]} | "
        f"y_angry={base_angry_pct:.2f}% | y_late={float(y_late.mean()) * 100.0:.2f}%"
    )
    print("\n--- TOP 15 NUMERIC/BOOL CORRELATIONS WITH y_angry ---")
    print(
        corr_df.dropna(subset=["spearman_y_angry"])
        .head(15)[
            [
                "feature",
                "checkpoint",
                "spearman_y_angry",
                "pearson_y_angry",
                "univariate_auc_y_angry",
                "spearman_y_late",
            ]
        ]
        .to_string(index=False)
    )
    print("\n--- BOOLEAN FLAG RISK LIFTS (y_angry %) ---")
    print(
        corr_df.dropna(subset=["true_y_angry_pct"])[
            ["feature", "checkpoint", "true_y_angry_pct", "false_y_angry_pct"]
        ].to_string(index=False)
    )
    print("\n--- CATEGORICAL ASSOCIATIONS (CRAMER'S V) ---")
    print(
        corr_df.dropna(subset=["cramers_v_y_angry"])[
            ["feature", "cramers_v_y_angry", "cramers_v_y_late"]
        ].to_string(index=False)
    )
    print("\n--- TOP CONTINUOUS FEATURES: Q1 vs Q8 y_angry % (has_items=True) ---")
    for feat, grp in bins_df.groupby("feature", sort=False):
        q_lo = grp.iloc[0]
        q_hi = grp.iloc[-1]
        print(
            f"  {feat:27s} | Q1 ({q_lo['bin_range']}): {q_lo['y_angry_pct']:5.2f}% "
            f"-> Q8 ({q_hi['bin_range']}): {q_hi['y_angry_pct']:5.2f}%"
        )
    print(f"\n[analysis] Saved CSVs & plots to {args.out_dir}")


if __name__ == "__main__":
    main()
