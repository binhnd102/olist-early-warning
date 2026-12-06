"""CLI entrypoint: train 2-Stage (T0 -> T1) Cascade, Operating Menu, SHAP, and plots -> output/."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.data.splits import load_chronological_splits
from src.evaluation.capacity_elbow import (
    CascadeEvalMetrics,
    CascadePolicy,
    evaluate_cascade_policy,
    fit_cascade_thresholds,
)
from src.evaluation.metrics import evaluate_predictions, get_git_sha
from src.evaluation.plots import plot_calibration_reliability, plot_capacity_elbow_curve
from src.models.cascade import save_cascade_artifact, train_and_score_cascade
from src.models.predict import (
    build_order_predictions,
    predictions_to_dataframe,
    select_archetype_showcase_indices,
)
from src.models.shap_explainer import generate_shap_artefacts

OPERATING_TIERS: tuple[tuple[str, float, float], ...] = (
    ("Conservative (Top 5%)", 0.05, 0.45),
    ("Recommended Elbow (Top 10%)", 0.10, 0.45),
    ("Aggressive (Top 20%)", 0.20, 0.40),
)


def _write_operating_menu_md(
    val_rows: list[CascadeEvalMetrics],
    test_rows: list[CascadeEvalMetrics],
    out_path: Path,
) -> None:
    lines = [
        "# 2-Stage (T0 -> T1) Cascade Operating Menu",
        "",
        "Thresholds `(tau_high_lcb, p_star_t1)` are frozen strictly on **Validation**",
        "(`Mar–Apr 2018`) and evaluated once on untouched **Holdout Test (May–Oct 2018)**.",
        "",
        "## Holdout Test Performance (May–Oct 2018, Base y_angry = 10.96%)",
        "",
        "| Tier | Budget K | Flagged | T0 / T1 | Prec | Recall | Lift | TP |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in test_rows:
        lines.append(
            f"| {r['tier_name']} | {r['k_budget_pct']:.0f}% | {r['flagged_pct']:.1f}% | "
            f"{r['n_flagged_t0']:,} / {r['n_flagged_t1']:,} | "
            f"**{r['combined_precision']*100:.1f}%** | {r['combined_recall']*100:.1f}% | "
            f"**{r['combined_lift']:.2f}×** | {r['tp_total']:,} |"
        )
    lines.extend(
        [
            "",
            "## Validation Performance (Mar–Apr 2018, Base y_angry = 17.79%)",
            "",
            "| Tier | Budget K | tau_high | p* (T1) | T0 / T1 | Prec | Recall | Lift |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in val_rows:
        lines.append(
            f"| {r['tier_name']} | {r['k_budget_pct']:.0f}% | {r['tau_high_lcb']:.4f} | "
            f"{r['p_star_t1']:.4f} | {r['n_flagged_t0']:,} / {r['n_flagged_t1']:,} | "
            f"{r['combined_precision']*100:.1f}% | {r['combined_recall']*100:.1f}% | "
            f"{r['combined_lift']:.2f}× |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Train final 2-stage cascade and emit all Ops artefacts into `output/`."""
    parser = argparse.ArgumentParser(description="Run 2-Stage T0->T1 Cascade & emit output/.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/mart/splits"))
    parser.add_argument("--staging-dir", type=Path, default=Path("data/staging"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    args = parser.parse_args(argv)

    t0_clock = time.perf_counter()
    splits = load_chronological_splits(args.splits_dir)
    bundle = train_and_score_cascade(
        train_df=splits.train,
        val_df=splits.val,
        test_df=splits.test,
        staging_dir=args.staging_dir,
    )
    vp = bundle.val_preds
    tp = bundle.test_preds

    # Fit 3-Row Operating Menu strictly on Validation, evaluate once on untouched Holdout Test
    policies: list[CascadePolicy] = []
    val_menu: list[CascadeEvalMetrics] = []
    test_menu: list[CascadeEvalMetrics] = []
    for tier_name, k_frac, t0_floor in OPERATING_TIERS:
        pol = fit_cascade_thresholds(
            y_val=vp.y_true,
            p_t0_val=vp.p_t0_raw,
            std_t0_val=vp.std_t0,
            p_t1_val=vp.p_t1_raw,
            k_frac=k_frac,
            t0_precision_floor=t0_floor,
            tier_name=tier_name,
        )
        policies.append(pol)
        val_menu.append(
            evaluate_cascade_policy(vp.y_true, vp.p_t0_raw, vp.std_t0, vp.p_t1_raw, pol)
        )
        test_menu.append(
            evaluate_cascade_policy(tp.y_true, tp.p_t0_raw, tp.std_t0, tp.p_t1_raw, pol)
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Save Operating Menu CSV + Markdown
    menu_df = pd.concat(
        [
            pd.DataFrame(val_menu).assign(split="val"),
            pd.DataFrame(test_menu).assign(split="test"),
        ],
        ignore_index=True,
    )
    menu_df.to_csv(args.out_dir / "operating_menu.csv", index=False)
    _write_operating_menu_md(val_menu, test_menu, args.out_dir / "operating_menu.md")

    # Save complete 3-layer metrics JSON
    m_t0_val = evaluate_predictions(vp.y_true, vp.p_t0_raw)
    m_t0_test = evaluate_predictions(tp.y_true, tp.p_t0_raw)
    m_t1_val = evaluate_predictions(vp.y_true, vp.p_t1_raw)
    m_t1_test = evaluate_predictions(tp.y_true, tp.p_t1_raw)
    m_t1_iso_test = evaluate_predictions(tp.y_true, tp.p_t1_cal)
    summary_payload = {
        "git_sha": get_git_sha(),
        "t0_bootstrap_val": m_t0_val,
        "t0_bootstrap_test": m_t0_test,
        "t1_ensemble_val": m_t1_val,
        "t1_ensemble_test": m_t1_test,
        "t1_isotonic_test": m_t1_iso_test,
        "operating_menu_val": val_menu,
        "operating_menu_test": test_menu,
    }
    (args.out_dir / "cascade_metrics.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Save diagnostic plots + TreeSHAP + sample Ops alerts
    plot_capacity_elbow_curve(
        vp.y_true,
        vp.p_t0_raw,
        vp.p_t1_raw,
        tp.y_true,
        tp.p_t0_raw,
        tp.p_t1_raw,
        args.out_dir / "capacity_elbow_curve.png",
    )
    plot_calibration_reliability(
        vp.y_true,
        vp.p_t1_raw,
        tp.y_true,
        tp.p_t1_raw,
        tp.p_t1_cal,
        args.out_dir / "calibration_reliability.png",
    )
    alerts_df = generate_shap_artefacts(
        shap_model=bundle.t1_shap_model,
        x_test=bundle.x_test_t1_lgb,
        feature_names=bundle.t1_feature_names,
        test_preds=tp,
        recommended_policy=policies[1],  # Recommended 10% Elbow
        out_plot_path=args.out_dir / "shap_summary.png",
        out_alerts_csv=args.out_dir / "sample_ops_alerts.csv",
    )

    # Generate balanced 4-archetype showcase of all 3 inference outputs
    ex_idx, ex_lbls = select_archetype_showcase_indices(tp, policies[1], per_group=3)
    ex_records = build_order_predictions(
        indices=ex_idx,
        archetype_labels=ex_lbls,
        preds=tp,
        policy=policies[1],
        shap_model=bundle.t1_shap_model,
        x_t1=bundle.x_test_t1_lgb,
        feature_names=bundle.t1_feature_names,
    )
    ex_df = predictions_to_dataframe(ex_records)
    ex_df.to_csv(args.out_dir / "ops_inference_examples.csv", index=False)
    md_lines = [
        "# 3-Output Inference Examples Across 4 Ops Archetypes (Holdout Test)",
        "",
        "| Archetype | Stage | P(Angry) | Log / Qual | Top-3 SHAP Drivers | Action | y |",
        "| :--- | :---: | ---: | :---: | :--- | :--- | :---: |",
    ]
    for rec in ex_records:
        md_lines.append(
            f"| {rec.archetype} | `{rec.alert_stage}` | **{rec.p_angry*100:.1f}%** | "
            f"{rec.logistics_share_pct:.0f}% / {rec.quality_share_pct:.0f}% | "
            f"{rec.top_3_shap_drivers} | {rec.prescribed_ops_action} | `{rec.actual_y_angry}` |"
        )
    (args.out_dir / "ops_inference_examples.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    model_path = save_cascade_artifact(
        bundle.artifact,
        policies=tuple(policies),
        path=args.out_dir / "models" / "cascade_bundle.joblib",
    )
    model_mb = model_path.stat().st_size / (1024 * 1024)
    elapsed = time.perf_counter() - t0_clock

    print(f"[cascade] Finished full 2-stage cascade + plots + SHAP in {elapsed:.2f}s:")
    print(f"  - Saved model bundle: {model_path} ({model_mb:.2f} MB)")
    print(
        f"  - T0 Bootstrap Val/Test ROC: {m_t0_val['roc_auc']:.4f} / {m_t0_test['roc_auc']:.4f}"
    )
    print(
        f"  - T1 50/30/20  Val/Test ROC: {m_t1_val['roc_auc']:.4f} / {m_t1_test['roc_auc']:.4f}"
    )
    print("\n--- HOLDOUT TEST 3-ROW OPERATING MENU (Frozen Val Thresholds) ---")
    for r in test_menu:
        print(
            f"  {r['tier_name']:28s} | Flagged={r['flagged_pct']:5.1f}% "
            f"(T0={r['n_flagged_t0']:,}, T1={r['n_flagged_t1']:,}) | "
            f"Prec={r['combined_precision']*100:5.1f}% ({r['combined_lift']:.2f}x) | "
            f"Recall={r['combined_recall']*100:5.1f}% | TP={r['tp_total']:,}"
        )
    print(f"\n[cascade] Wrote {len(alerts_df)} sample Ops alerts + plots to {args.out_dir}")


if __name__ == "__main__":
    main()
