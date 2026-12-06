"""CLI entrypoint: aggregate all `experiments/*/results*.json` into `output/experiment_summary`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def collect_experiment_reports(
    experiments_dir: Path,
    out_dir: Path,
) -> pd.DataFrame:
    """Scan `experiments/*/results*.json` and write CSV + Markdown comparison tables."""
    json_files = sorted(experiments_dir.glob("*/results*.json"))
    rows: list[dict[str, object]] = []
    for path in json_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        val = data["val"]
        test = data["test"]
        cv = data.get("train_cv", {})
        rows.append(
            {
                "experiment": data["experiment"],
                "checkpoint": data["checkpoint"],
                "n_features": int(data["n_features"]),
                "model_family": data["model_family"],
                "cv_roc": cv.get("roc_auc_mean"),
                "cv_pr": cv.get("pr_auc_mean"),
                "val_roc": val["roc_auc"],
                "val_pr": val["pr_auc"],
                "val_brier": val["brier_score"],
                "val_p10": round(float(val["top_k"]["k10"]["precision"]) * 100.0, 1),
                "test_roc": test["roc_auc"],
                "test_pr": test["pr_auc"],
                "test_brier": test["brier_score"],
                "test_p05": round(float(test["top_k"]["k05"]["precision"]) * 100.0, 1),
                "test_lift05": test["top_k"]["k05"]["lift"],
                "test_p10": round(float(test["top_k"]["k10"]["precision"]) * 100.0, 1),
                "test_lift10": test["top_k"]["k10"]["lift"],
                "git_sha": data["git_sha"],
            }
        )

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "experiment_summary.csv"
    md_path = out_dir / "experiment_summary.md"
    df.to_csv(csv_path, index=False)

    # Build clean Markdown table without requiring external tabulate dependency
    cols = [
        "experiment",
        "checkpoint",
        "n_features",
        "cv_roc",
        "val_roc",
        "val_pr",
        "test_roc",
        "test_pr",
        "test_p05",
        "test_lift05",
        "test_p10",
        "git_sha",
    ]
    lines = [
        "# Experiment Progression Summary",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


def main(argv: list[str] | None = None) -> None:
    """Aggregate experiment JSON reports into output/."""
    parser = argparse.ArgumentParser(description="Collect experiment JSON reports into output/.")
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    args = parser.parse_args(argv)

    df = collect_experiment_reports(args.experiments_dir, args.out_dir)
    print(f"[reports] Aggregated {len(df)} experiment result(s) -> {args.out_dir}")


if __name__ == "__main__":
    main()
