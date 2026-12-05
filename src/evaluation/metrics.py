"""3-layer evaluation framework: Ops Top-K value, probability calibration, and PR/ROC-AUC."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.contracts.exceptions import ContractViolationError

if TYPE_CHECKING:
    from src.evaluation.temporal_cv import CVSummary


class TopKMetrics(TypedDict):
    """Layer 1 (Ops Value): metrics at a fixed daily intervention budget K."""

    k_frac: float
    n_flagged: int
    tp: int
    precision: float
    recall: float
    lift: float
    threshold: float


class SplitMetrics(TypedDict):
    """Complete 3-layer evaluation payload for a single split (Val or Test)."""

    n_samples: int
    n_positive: int
    base_rate: float
    pr_auc: float
    roc_auc: float
    brier_score: float
    ece: float
    top_k: dict[str, TopKMetrics]


class ExperimentResult(TypedDict):
    """Canonical schema persisted to `experiments/<exp>/results.json`."""

    experiment: str
    model_family: str
    checkpoint: str
    cohort_filter: str
    n_features: int
    features: list[str]
    git_sha: str
    train_cv: CVSummary
    val: SplitMetrics
    test: SplitMetrics
    notes: str


def get_git_sha() -> str:
    """Return short current git commit SHA (or 'unknown' if outside a git repo)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or "unknown"
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def _validate_arrays(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp):
        msg = f"Mismatched 1D array lengths: y_true={yt.shape}, y_prob={yp.shape}"
        raise ContractViolationError(msg)
    if len(yt) == 0:
        raise ContractViolationError("Cannot evaluate empty prediction arrays")
    if np.isnan(yp).any() or (yp < 0.0).any() or (yp > 1.0).any():
        raise ContractViolationError("Predicted probabilities violate [0, 1] bounds or contain NaN")
    return yt, yp


def compute_ece(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error across `n_bins` equal-width probability bins."""
    yt, yp = _validate_arrays(y_true, y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(yt))
    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        mask = (yp >= lo) & (yp <= hi) if i == n_bins - 1 else (yp >= lo) & (yp < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(yt[mask].mean())
        conf = float(yp[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def top_k_metrics(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
    k_frac: float,
) -> TopKMetrics:
    """Compute Precision@K, Recall@K, Lift@K, and TP@K for the top `k_frac` riskiest orders."""
    if not (0.0 < k_frac <= 1.0):
        msg = f"k_frac must be in (0, 1], got {k_frac}"
        raise ContractViolationError(msg)

    yt, yp = _validate_arrays(y_true, y_prob)
    n = len(yt)
    n_flagged = max(1, int(round(n * k_frac)))
    # Break exact score ties randomly (fixed seed) so chronological row order never biases Dummy
    tie_breaker = np.random.default_rng(42).random(n)
    order = np.lexsort((tie_breaker, -yp))
    top_idx = order[:n_flagged]

    tp = int(yt[top_idx].sum())
    n_pos = int(yt.sum())
    base_rate = float(n_pos / n)
    precision = float(tp / n_flagged)
    recall = float(tp / n_pos) if n_pos > 0 else 0.0
    lift = float(precision / base_rate) if base_rate > 0.0 else 0.0
    threshold = float(yp[top_idx[-1]])

    return TopKMetrics(
        k_frac=round(k_frac, 4),
        n_flagged=n_flagged,
        tp=tp,
        precision=round(precision, 4),
        recall=round(recall, 4),
        lift=round(lift, 4),
        threshold=round(threshold, 4),
    )


def evaluate_predictions(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
    k_fracs: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> SplitMetrics:
    """Compute all 3 evaluation layers (Ops Top-K, Calibration, PR/ROC-AUC)."""
    yt, yp = _validate_arrays(y_true, y_prob)
    n_samples = len(yt)
    n_pos = int(yt.sum())
    base_rate = float(n_pos / n_samples)

    roc = float(roc_auc_score(yt, yp)) if 0 < n_pos < n_samples else 0.5
    pr = float(average_precision_score(yt, yp)) if n_pos > 0 else 0.0
    brier = float(brier_score_loss(yt, yp))
    ece = compute_ece(yt, yp, n_bins=10)

    top_k: dict[str, TopKMetrics] = {}
    for kf in k_fracs:
        key = f"k{int(round(kf * 100)):02d}"
        top_k[key] = top_k_metrics(yt, yp, k_frac=kf)

    return SplitMetrics(
        n_samples=n_samples,
        n_positive=n_pos,
        base_rate=round(base_rate, 4),
        pr_auc=round(pr, 4),
        roc_auc=round(roc, 4),
        brier_score=round(brier, 4),
        ece=round(ece, 4),
        top_k=top_k,
    )
