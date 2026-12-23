"""Active learning acquisition strategies (random, uncertainty, diversity, hybrid)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler

from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import CellType, MapSpec, TaskConfig
from atlas.uncertainty.ensemble import PolicyEnsemble

ARCHETYPE_LIST = (
    "corridor_h",
    "corridor_v",
    "locked_room",
    "pillars",
    "random_obstacles",
    "rooms_2x2",
)


def extract_map_features(maps: Sequence[MapSpec]) -> np.ndarray:
    """Compute standardized structural features per map (uses zero oracle actions)."""
    raw: list[list[float]] = []
    for m in maps:
        area = float(m.height * m.width)
        wall_frac = float((m.grid == CellType.WALL).sum()) / area
        trap_frac = float((m.grid == CellType.TRAP).sum()) / area
        has_key = float((m.grid == CellType.KEY).sum() > 0)
        has_door = float((m.grid == CellType.DOOR).sum() > 0)
        n_hazards = float(len(m.hazards))
        manhattan = float(abs(m.start[0] - m.goal[0]) + abs(m.start[1] - m.goal[1])) / float(
            m.height + m.width
        )
        sr, sc = m.start[0] / m.height, m.start[1] / m.width
        gr, gc = m.goal[0] / m.height, m.goal[1] / m.width
        arch_oh = [1.0 if m.archetype == a else 0.0 for a in ARCHETYPE_LIST]
        raw.append(
            [wall_frac, trap_frac, has_key, has_door, n_hazards, manhattan, sr, sc, gr, gc]
            + arch_oh
        )
    arr = np.asarray(raw, dtype=np.float32)
    return StandardScaler().fit_transform(arr).astype(np.float32)


def score_maps_uncertainty(
    ensemble: PolicyEnsemble,
    maps: Sequence[MapSpec],
    *,
    task: TaskConfig,
    rollout_steps: int = 12,
) -> np.ndarray:
    """Score unlabeled maps by mean ensemble mutual information over a short rollout."""
    if not maps:
        return np.empty((0,), dtype=np.float32)
    env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=True)
    scores = np.zeros(len(maps), dtype=np.float32)
    for i, spec in enumerate(maps):
        obs, _ = env.reset(seed=spec.seed, options={"map_index": i})
        step_mi: list[float] = []
        for _ in range(rollout_steps):
            est = ensemble.estimate(obs)
            step_mi.append(est.mutual_info)
            obs, _, term, trunc, _ = env.step(est.action)
            if term or trunc:
                break
        scores[i] = float(np.mean(step_mi)) if step_mi else 0.0
    return scores


def greedy_k_center(
    features: np.ndarray,
    already_selected: Sequence[int],
    candidates: Sequence[int],
    batch_size: int,
    rng: np.random.Generator,
) -> list[int]:
    """Select `batch_size` indices from `candidates` maximizing min distance to selected set."""
    cand_list = list(candidates)
    if batch_size >= len(cand_list):
        return cand_list

    chosen: list[int] = []
    if not already_selected:
        first = int(rng.choice(cand_list))
        chosen.append(first)
        cand_list.remove(first)
        min_dists = np.linalg.norm(
            features[cand_list] - features[first][None, :], axis=1
        )
    else:
        sel_feats = features[list(already_selected)]
        cand_feats = features[cand_list]
        # Pairwise distance matrix (len(cand), len(sel))
        dists = np.linalg.norm(cand_feats[:, None, :] - sel_feats[None, :, :], axis=-1)
        min_dists = dists.min(axis=1)

    while len(chosen) < batch_size and cand_list:
        best_pos = int(np.argmax(min_dists))
        best_idx = cand_list.pop(best_pos)
        chosen.append(best_idx)
        if not cand_list:
            break
        min_dists = np.delete(min_dists, best_pos)
        new_d = np.linalg.norm(features[cand_list] - features[best_idx][None, :], axis=1)
        min_dists = np.minimum(min_dists, new_d)
    return chosen


def select_batch(
    *,
    strategy: str,
    pool_indices: Sequence[int],
    labeled_indices: Sequence[int],
    batch_size: int,
    features: np.ndarray,
    uncertainty_scores: np.ndarray | None,
    rng: np.random.Generator,
) -> list[int]:
    """Select `batch_size` pool indices under one of the 4 blueprint strategies."""
    pool = list(pool_indices)
    if batch_size >= len(pool):
        return pool

    if strategy == "random":
        chosen = rng.choice(pool, size=batch_size, replace=False)
        return [int(i) for i in chosen]

    if strategy == "uncertainty":
        if uncertainty_scores is None:
            raise ValueError("uncertainty_scores required for 'uncertainty' strategy.")
        order = np.argsort(-uncertainty_scores, kind="mergesort")
        return [pool[int(j)] for j in order[:batch_size]]

    if strategy == "diversity":
        return greedy_k_center(features, labeled_indices, pool, batch_size, rng)

    if strategy == "hybrid":
        if uncertainty_scores is None:
            raise ValueError("uncertainty_scores required for 'hybrid' strategy.")
        shortlist_k = min(len(pool), batch_size * 3)
        order = np.argsort(-uncertainty_scores, kind="mergesort")
        shortlist = [pool[int(j)] for j in order[:shortlist_k]]
        return greedy_k_center(features, labeled_indices, shortlist, batch_size, rng)

    raise ValueError(f"Unknown active learning strategy: '{strategy}'")
