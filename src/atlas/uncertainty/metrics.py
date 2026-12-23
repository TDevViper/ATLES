"""Calibration, AUROC, and selective-prediction (coverage vs success) metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def compute_auroc_with_bootstrap(
    y_failure: np.ndarray,
    uncertainty: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (auroc, ci_low, ci_high) measuring how well uncertainty predicts failure."""
    y = np.asarray(y_failure, dtype=int)
    u = np.asarray(uncertainty, dtype=float)
    if len(np.unique(y)) < 2:
        return (float("nan"), float("nan"), float("nan"))
    point = float(roc_auc_score(y, u))
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        boots.append(float(roc_auc_score(yb, u[idx])))
    if not boots:
        return (point, point, point)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return (point, float(lo), float(hi))


def brier_score(y_success: np.ndarray, confidence: np.ndarray) -> float:
    """Compute Brier score E[(confidence - success)^2] (lower is better)."""
    y = np.asarray(y_success, dtype=float)
    c = np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0)
    return float(np.mean((c - y) ** 2))


def expected_calibration_error(
    y_success: np.ndarray,
    confidence: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, pd.DataFrame]:
    """Compute ECE and return bin-level reliability table."""
    y = np.asarray(y_success, dtype=float)
    c = np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (c >= lo) & (c <= hi)
        else:
            mask = (c >= lo) & (c < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append(
                {
                    "bin_low": float(lo),
                    "bin_high": float(hi),
                    "count": 0,
                    "mean_conf": float("nan"),
                    "empirical_acc": float("nan"),
                }
            )
            continue
        mc = float(c[mask].mean())
        acc = float(y[mask].mean())
        ece += (cnt / max(1, n)) * abs(acc - mc)
        rows.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": cnt,
                "mean_conf": mc,
                "empirical_acc": acc,
            }
        )
    return float(ece), pd.DataFrame(rows)


def coverage_success_curve(
    y_success: np.ndarray,
    uncertainty: np.ndarray,
    *,
    coverages: np.ndarray | None = None,
) -> tuple[pd.DataFrame, float]:
    """Evaluate selective prediction: keep the lowest-uncertainty fraction of episodes.

    Returns (curve_df, aurc) where risk = 1 - success_on_accepted and AURC is the
    area under the risk-coverage curve (lower AURC = better abstention ranking).
    """
    y = np.asarray(y_success, dtype=float)
    u = np.asarray(uncertainty, dtype=float)
    if coverages is None:
        coverages = np.linspace(0.1, 1.0, 19)

    # Sort ascending by uncertainty; use stable ties for reproducibility.
    order = np.argsort(u, kind="mergesort")
    y_sorted = y[order]
    n = len(y_sorted)

    rows = []
    for cov in coverages:
        k = max(1, int(round(float(cov) * n)))
        accepted_sr = float(y_sorted[:k].mean())
        rows.append(
            {
                "coverage": float(k / n),
                "n_accepted": k,
                "success_rate": accepted_sr,
                "risk": 1.0 - accepted_sr,
                "threshold": float(u[order[k - 1]]),
            }
        )
    df = pd.DataFrame(rows)
    aurc = float(np.trapezoid(df["risk"].to_numpy(), df["coverage"].to_numpy()))
    return df, aurc
