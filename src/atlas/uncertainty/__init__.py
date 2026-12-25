"""Ensemble uncertainty estimation, calibration, and abstention utilities."""

from atlas.uncertainty.ensemble import PolicyEnsemble, UncertaintyEstimate
from atlas.uncertainty.metrics import (
    brier_score,
    compute_auroc_with_bootstrap,
    compute_first_k_signals,
    coverage_success_curve,
    evaluate_online_abstention_signals,
    expected_calibration_error,
)

__all__ = [
    "PolicyEnsemble",
    "UncertaintyEstimate",
    "brier_score",
    "compute_auroc_with_bootstrap",
    "compute_first_k_signals",
    "coverage_success_curve",
    "evaluate_online_abstention_signals",
    "expected_calibration_error",
]
