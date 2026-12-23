"""Unit tests for ensemble uncertainty, AUROC, ECE, Brier, and coverage-success curves."""

from __future__ import annotations

import numpy as np

from atlas.uncertainty import (
    brier_score,
    compute_auroc_with_bootstrap,
    coverage_success_curve,
    expected_calibration_error,
)


def test_auroc_perfect_and_random_ranking() -> None:
    y_fail = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    u_perfect = np.array([0.05, 0.1, 0.2, 0.25, 0.7, 0.8, 0.9, 0.95])
    auc, lo, hi = compute_auroc_with_bootstrap(y_fail, u_perfect, n_bootstrap=300, seed=0)
    assert auc == 1.0
    assert lo == 1.0 and hi == 1.0


def test_coverage_success_curve_improves_with_abstention() -> None:
    y_succ = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    u = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.6, 0.7, 0.8, 0.9, 0.95])
    cdf, aurc = coverage_success_curve(y_succ, u)
    # At 50% coverage (lowest uncertainty half), success must be 100%; at 100%, 50%.
    sr_50 = float(cdf.loc[(cdf["coverage"] - 0.5).abs().idxmin(), "success_rate"])
    sr_100 = float(cdf.loc[cdf["coverage"] == 1.0, "success_rate"].iloc[0])
    assert sr_50 == 1.0
    assert sr_100 == 0.5
    assert 0.0 <= aurc < 0.25


def test_calibration_ece_and_brier() -> None:
    y_succ = np.array([1, 1, 0, 0])
    conf_good = np.array([0.95, 0.95, 0.05, 0.05])
    conf_bad = np.array([0.1, 0.1, 0.9, 0.9])
    ece_good, rel = expected_calibration_error(y_succ, conf_good, n_bins=5)
    ece_bad, _ = expected_calibration_error(y_succ, conf_bad, n_bins=5)
    assert len(rel) == 5
    assert ece_good < ece_bad
    assert brier_score(y_succ, conf_good) < brier_score(y_succ, conf_bad)
