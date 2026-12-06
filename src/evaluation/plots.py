"""Publication-grade Capacity Elbow and Calibration Reliability plots for output/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.metrics import compute_ece, top_k_metrics


def plot_capacity_elbow_curve(
    y_val: NDArray[np.int64],
    p_t0_val: NDArray[np.float64],
    p_t1_val: NDArray[np.float64],
    y_test: NDArray[np.int64],
    p_t0_test: NDArray[np.float64],
    p_t1_test: NDArray[np.float64],
    out_path: Path,
) -> None:
    """Plot Precision@K elbow curves for T0 vs T1 on Validation and Holdout Test."""
    k_grid = np.linspace(0.02, 0.25, 24)
    k_pct = k_grid * 100.0

    def _curve(y: NDArray[np.int64], p: NDArray[np.float64]) -> list[float]:
        return [top_k_metrics(y, p, float(k))["precision"] * 100.0 for k in k_grid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True)

    for ax, title, y, pt0, pt1 in (
        (ax1, "Validation (Mar–Apr 2018)", y_val, p_t0_val, p_t1_val),
        (ax2, "Holdout Test (May–Oct 2018)", y_test, p_t0_test, p_t1_test),
    ):
        base_pct = float(y.mean()) * 100.0
        ax.plot(
            k_pct,
            _curve(y, pt0),
            color="#16a34a",
            linewidth=2.2,
            label="Stage 1: T0 (25 feat)",
        )
        ax.plot(
            k_pct,
            _curve(y, pt1),
            color="#2563eb",
            linewidth=2.4,
            label="Stage 2: T1 50/30/20 (33 feat)",
        )
        ax.axhline(
            base_pct,
            color="#64748b",
            linestyle="--",
            linewidth=1.2,
            label=f"Random ({base_pct:.1f}%)",
        )
        markers = ((5, "#0ea5e9", "5%"), (10, "#dc2626", "10% Elbow"), (20, "#f59e0b", "20%"))
        for k_mark, col, lbl in markers:
            ax.axvline(k_mark, color=col, linestyle=":", linewidth=1.3, alpha=0.85)
            ax.text(k_mark + 0.3, 62.0, lbl, color=col, fontsize=8, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Daily Ops Capacity Budget K (% of Orders Flagged)")
        ax.set_xlim(2, 25)
        ax.set_ylim(0, 68)
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5)

    ax1.set_ylabel("Precision@K (% Truly Angry 1–2★)")
    fig.suptitle(
        "Capacity Elbow Curve: T0 Early-Action vs. T1 Final Ensemble Precision",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_calibration_reliability(
    y_val: NDArray[np.int64],
    p_val_raw: NDArray[np.float64],
    y_test: NDArray[np.int64],
    p_test_raw: NDArray[np.float64],
    p_test_cal: NDArray[np.float64],
    out_path: Path,
) -> None:
    """Plot Calibration Reliability curves on Validation and Holdout Test (showing regime shift)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), sharey=True)

    for ax, title, y, curves in (
        (
            ax1,
            "Validation (Mar–Apr 2018 · Base 17.8%)",
            y_val,
            [("T1 Raw Ensemble", p_val_raw, "#2563eb")],
        ),
        (
            ax2,
            "Holdout Test (May–Oct 2018 · Base 11.0%)",
            y_test,
            [
                ("T1 Raw Ensemble", p_test_raw, "#2563eb"),
                ("Val-Isotonic Calibrated", p_test_cal, "#dc2626"),
            ],
        ),
    ):
        ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.1, label="Perfect")
        for lbl, probs, col in curves:
            frac_pos, mean_pred = calibration_curve(y, probs, n_bins=10, strategy="quantile")
            ece = compute_ece(y, probs, n_bins=10)
            ax.plot(
                mean_pred,
                frac_pos,
                marker="o",
                linewidth=2.0,
                color=col,
                label=f"{lbl} (ECE={ece:.3f})",
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Mean Predicted P(y_angry)")
        ax.set_xlim(0, 0.85)
        ax.set_ylim(0, 0.85)
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.legend(loc="upper left", fontsize=8.5)

    ax1.set_ylabel("Observed y_angry Frequency")
    fig.suptitle(
        "Calibration Reliability Curve (Highlighting Mar–Apr Strike -> May–Oct Base-Rate Shift)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
