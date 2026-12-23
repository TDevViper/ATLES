"""Unit tests for active learning selection strategies."""

from __future__ import annotations

import numpy as np

from atlas.active import greedy_k_center, select_batch


def test_greedy_k_center_picks_distant_points() -> None:
    feats = np.array(
        [
            [0.0, 0.0],  # already selected
            [0.1, 0.0],  # near selected
            [10.0, 0.0],  # far
            [0.0, 10.0],  # far and orthogonal
        ],
        dtype=np.float32,
    )
    rng = np.random.default_rng(0)
    picked = greedy_k_center(
        feats, already_selected=[0], candidates=[1, 2, 3], batch_size=2, rng=rng
    )
    assert set(picked) == {2, 3}


def test_select_batch_all_four_strategies() -> None:
    feats = np.arange(20, dtype=np.float32).reshape(10, 2)
    u = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6], dtype=np.float32)
    pool = [2, 3, 4, 5, 6, 7, 8, 9]
    labeled = [0, 1]
    rng = np.random.default_rng(42)

    rnd = select_batch(
        strategy="random",
        pool_indices=pool,
        labeled_indices=labeled,
        batch_size=3,
        features=feats,
        uncertainty_scores=None,
        rng=rng,
    )
    assert len(rnd) == 3

    unc = select_batch(
        strategy="uncertainty",
        pool_indices=pool,
        labeled_indices=labeled,
        batch_size=3,
        features=feats,
        uncertainty_scores=u,
        rng=rng,
    )
    assert unc == [3, 5, 7]

    div = select_batch(
        strategy="diversity",
        pool_indices=pool,
        labeled_indices=labeled,
        batch_size=3,
        features=feats,
        uncertainty_scores=None,
        rng=rng,
    )
    assert len(div) == 3 and len(set(div)) == 3

    hyb = select_batch(
        strategy="hybrid",
        pool_indices=pool,
        labeled_indices=labeled,
        batch_size=2,
        features=feats,
        uncertainty_scores=u,
        rng=rng,
    )
    assert len(hyb) == 2 and all(i in pool for i in hyb)
