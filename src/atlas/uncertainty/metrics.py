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


def compute_first_k_signals(
    positions: list[tuple[int, int]],
    actions: list[int],
    ent_trace: list[float],
    *,
    k: int = 10,
) -> dict[str, float | int]:
    """Compute online abstention signals strictly from the first k executed steps.

    - positions: length T + 1 (start position plus post-step position after each action).
    - actions: length T (discrete Action ints executed).
    - ent_trace: length T (predictive entropy before each executed action).
    """
    n_steps = min(k, len(actions))
    visited: set[tuple[int, int]] = {positions[0]}
    revisits = 0
    bumps = 0
    backtracks = 0
    bumps_or_backtracks = 0
    prev_pos: tuple[int, int] | None = None

    for t in range(n_steps):
        cur_pos = positions[t]
        next_pos = positions[t + 1]
        act = int(actions[t])
        if next_pos in visited:
            revisits += 1
        visited.add(next_pos)

        is_bump = (act in (0, 1, 2, 3)) and (next_pos == cur_pos)
        is_backtrack = (prev_pos is not None) and (next_pos == prev_pos) and (next_pos != cur_pos)
        bumps += int(is_bump)
        backtracks += int(is_backtrack)
        bumps_or_backtracks += int(is_bump or is_backtrack)
        prev_pos = cur_pos

    return {
        "steps_observed": n_steps,
        "revisits_first10": int(revisits),
        "bumps_first10": int(bumps),
        "backtracks_first10": int(backtracks),
        "bumps_backtracks_first10": int(bumps_or_backtracks),
        "ent_first10": float(np.mean(ent_trace[:k])) if ent_trace else float("nan"),
    }


def evaluate_online_abstention_signals(
    df: pd.DataFrame,
    signals: tuple[str, ...] = (
        "revisits_first10",
        "bumps_backtracks_first10",
        "ent_first10",
    ),
    *,
    seed: int = 42,
    n_bootstrap: int = 2000,
) -> tuple[pd.DataFrame, dict[str, tuple[pd.DataFrame, float]]]:
    """Compute overall and per-difficulty failure AUROCs (with CIs) and coverage curves."""
    y_fail = (1 - df["success"].astype(int)).to_numpy()
    y_succ = df["success"].astype(int).to_numpy()
    auc_rows: list[dict] = []
    curves: dict[str, tuple[pd.DataFrame, float]] = {}

    for sig in signals:
        vals = df[sig].to_numpy(dtype=float)
        auc, lo, hi = compute_auroc_with_bootstrap(
            y_fail, vals, n_bootstrap=n_bootstrap, seed=seed
        )
        cdf, aurc = coverage_success_curve(y_succ, vals)
        curves[sig] = (cdf, aurc)
        auc_rows.append(
            {
                "scope": "overall",
                "difficulty": "ALL",
                "signal": sig,
                "n_maps": int(len(df)),
                "success_rate": float(y_succ.mean()),
                "auroc_failure": auc,
                "ci_low": lo,
                "ci_high": hi,
                "aurc": aurc,
            }
        )
        for diff in sorted(df["difficulty"].unique()):
            sub = df[df["difficulty"] == diff]
            d_auc, d_lo, d_hi = compute_auroc_with_bootstrap(
                (1 - sub["success"].astype(int)).to_numpy(),
                sub[sig].to_numpy(dtype=float),
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            _, d_aurc = coverage_success_curve(
                sub["success"].astype(int).to_numpy(),
                sub[sig].to_numpy(dtype=float),
            )
            auc_rows.append(
                {
                    "scope": "difficulty",
                    "difficulty": diff,
                    "signal": sig,
                    "n_maps": int(len(sub)),
                    "success_rate": float(sub["success"].mean()),
                    "auroc_failure": d_auc,
                    "ci_low": d_lo,
                    "ci_high": d_hi,
                    "aurc": d_aurc,
                }
            )
    return pd.DataFrame(auc_rows), curves


def paired_auroc_diff_bootstrap(
    y_failure: np.ndarray,
    signal_a: np.ndarray,
    signal_b: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired map-bootstrap 95% CI for AUROC(signal_a) - AUROC(signal_b)."""
    y = np.asarray(y_failure, dtype=int)
    a = np.asarray(signal_a, dtype=float)
    b = np.asarray(signal_b, dtype=float)
    if len(np.unique(y)) < 2:
        return (float("nan"), float("nan"), float("nan"))
    point = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    rng = np.random.default_rng(seed)
    n = len(y)
    boots: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        boots.append(float(roc_auc_score(yb, a[idx]) - roc_auc_score(yb, b[idx])))
    if not boots:
        return (point, point, point)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return (point, float(lo), float(hi))


def evaluate_paired_auroc_diffs(
    df: pd.DataFrame,
    primary: str = "ent_first10",
    baselines: tuple[str, ...] = ("revisits_first10", "bumps_backtracks_first10"),
    *,
    seed: int = 42,
    n_bootstrap: int = 2000,
) -> pd.DataFrame:
    """Compute paired AUROC(primary) - AUROC(baseline) overall and per difficulty."""
    rows: list[dict] = []
    scopes: list[tuple[str, str, pd.DataFrame]] = [("overall", "ALL", df)]
    for diff in sorted(df["difficulty"].unique()):
        scopes.append(("difficulty", diff, df[df["difficulty"] == diff]))

    for scope, diff, sub in scopes:
        yf = (1 - sub["success"].astype(int)).to_numpy()
        pa = sub[primary].to_numpy(dtype=float)
        for base in baselines:
            pb = sub[base].to_numpy(dtype=float)
            diff_val, lo, hi = paired_auroc_diff_bootstrap(
                yf, pa, pb, n_bootstrap=n_bootstrap, seed=seed
            )
            rows.append(
                {
                    "scope": scope,
                    "difficulty": diff,
                    "comparison": f"{primary} - {base}",
                    "n_maps": int(len(sub)),
                    "diff_auroc": diff_val,
                    "ci_low": lo,
                    "ci_high": hi,
                    "excl_zero": bool(lo > 0.0 or hi < 0.0),
                }
            )
    return pd.DataFrame(rows)
