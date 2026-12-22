"""Episode-structured demonstration storage, generation, and automated data checks."""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from atlas.env.astar import solve_expert
from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import ACTION_NAMES, Action, MapSpec, TaskConfig


@dataclass
class DemoEpisode:
    """One complete demonstration episode (observations stored compactly as float16/uint8)."""

    map_id: str
    family_id: str
    difficulty: str
    source: str  # "astar" | "human" | "dagger"
    obs: np.ndarray  # shape (T, C, H, W)
    actions: np.ndarray  # shape (T,), dtype int64
    episode_return: float
    success: bool
    astar_steps: int | None = None
    metadata: dict[str, Any] | None = None

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])


def get_git_commit_hash() -> str:
    """Return current HEAD commit hash or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def generate_expert_demos(
    maps: Sequence[MapSpec],
    *,
    task: TaskConfig | None = None,
    include_hazard_phase: bool = True,
    source: str = "astar",
    max_steps: int = 100,
) -> tuple[list[DemoEpisode], list[str]]:
    """Run the deterministic oracle on every map and record (obs, action) episodes.

    Returns (kept_episodes, dropped_map_ids). Failed/unsolvable maps are dropped and logged.
    """
    env_task = task if task is not None else TaskConfig(max_steps=max_steps)
    env = GridWorldEnv(
        maps=maps,
        task=env_task,
        include_hazard_phase=include_hazard_phase,
    )
    episodes: list[DemoEpisode] = []
    dropped: list[str] = []

    for idx, spec in enumerate(maps):
        plan = solve_expert(
            spec,
            avoid_traps=True,
            max_time_steps=env_task.max_steps,
        )
        if not plan.solvable or not plan.actions:
            dropped.append(spec.map_id)
            continue

        obs, info = env.reset(seed=spec.seed, options={"map_index": idx})
        obs_list: list[np.ndarray] = []
        act_list: list[int] = []
        terminated = False
        truncated = False

        for act in plan.actions:
            obs_list.append(obs.copy())
            act_list.append(int(act))
            obs, _, terminated, truncated, info = env.step(int(act))
            if terminated or truncated:
                break

        if not info["success"] or len(act_list) == 0:
            dropped.append(spec.map_id)
            continue

        obs_arr = np.asarray(obs_list, dtype=np.float16)
        act_arr = np.asarray(act_list, dtype=np.int64)
        episodes.append(
            DemoEpisode(
                map_id=spec.map_id,
                family_id=spec.family_id,
                difficulty=spec.difficulty.value,
                source=source,
                obs=obs_arr,
                actions=act_arr,
                episode_return=float(info["total_reward"]),
                success=True,
                astar_steps=plan.cost,
                metadata={"planner": plan.planner, "seed": spec.seed},
            )
        )

    return episodes, dropped


def save_demos(
    episodes: Sequence[DemoEpisode],
    output_dir: str | Path,
    *,
    seed: int = 0,
    include_hazard_phase: bool = True,
    dropped_maps: Sequence[str] = (),
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save episodes into compressed NumPy arrays + a JSON index."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if episodes:
        obs_cat = np.concatenate([ep.obs for ep in episodes], axis=0)
        act_cat = np.concatenate([ep.actions for ep in episodes], axis=0)
    else:
        obs_cat = np.empty((0,), dtype=np.float16)
        act_cat = np.empty((0,), dtype=np.int64)

    offsets: list[list[int]] = []
    ep_index: list[dict[str, Any]] = []
    cursor = 0
    for ep in episodes:
        start, end = cursor, cursor + ep.length
        offsets.append([start, end])
        cursor = end
        ep_index.append(
            {
                "map_id": ep.map_id,
                "family_id": ep.family_id,
                "difficulty": ep.difficulty,
                "source": ep.source,
                "start": start,
                "end": end,
                "length": ep.length,
                "episode_return": ep.episode_return,
                "success": ep.success,
                "astar_steps": ep.astar_steps,
                "metadata": ep.metadata or {},
            }
        )

    np.savez_compressed(out / "transitions.npz", obs=obs_cat, actions=act_cat)
    index_payload: dict[str, Any] = {
        "n_episodes": len(episodes),
        "n_transitions": int(act_cat.shape[0]),
        "include_hazard_phase": include_hazard_phase,
        "seed": seed,
        "git_commit": get_git_commit_hash(),
        "dropped_maps": list(dropped_maps),
        "action_counts": action_distribution(episodes),
        "difficulty_counts": dict(sorted(Counter(ep.difficulty for ep in episodes).items())),
        "unique_families": len({ep.family_id for ep in episodes}),
        "extra_metadata": extra_metadata or {},
        "episodes": ep_index,
    }
    (out / "index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return out


def load_demos(demo_dir: str | Path) -> tuple[list[DemoEpisode], dict[str, Any]]:
    """Load episodes and index metadata saved by `save_demos`."""
    d = Path(demo_dir)
    index = json.loads((d / "index.json").read_text(encoding="utf-8"))
    data = np.load(d / "transitions.npz")
    obs_all = data["obs"]
    act_all = data["actions"]

    episodes: list[DemoEpisode] = []
    for meta in index["episodes"]:
        s, e = int(meta["start"]), int(meta["end"])
        episodes.append(
            DemoEpisode(
                map_id=meta["map_id"],
                family_id=meta["family_id"],
                difficulty=meta["difficulty"],
                source=meta["source"],
                obs=obs_all[s:e],
                actions=act_all[s:e],
                episode_return=float(meta["episode_return"]),
                success=bool(meta["success"]),
                astar_steps=meta.get("astar_steps"),
                metadata=meta.get("metadata", {}),
            )
        )
    return episodes, index


def verify_demo_leakage(
    episodes: Sequence[DemoEpisode],
    val_maps: Sequence[MapSpec],
    test_maps: Sequence[MapSpec],
    *,
    extra_forbidden_maps: Sequence[MapSpec] = (),
) -> None:
    """Ensure no demonstration map_id or family_id overlaps with any eval split."""
    forbidden = list(val_maps) + list(test_maps) + list(extra_forbidden_maps)
    forbidden_families = {m.family_id for m in forbidden}
    forbidden_maps = {m.map_id for m in forbidden}
    for ep in episodes:
        if ep.family_id in forbidden_families:
            raise ValueError(f"Demo family leakage: {ep.family_id} ({ep.map_id})")
        if ep.map_id in forbidden_maps:
            raise ValueError(f"Demo map leakage: {ep.map_id}")


def action_distribution(episodes: Sequence[DemoEpisode]) -> dict[str, int]:
    """Return total action counts keyed by action name."""
    counts: Counter[int] = Counter()
    for ep in episodes:
        for a in ep.actions.tolist():
            counts[int(a)] += 1
    return {ACTION_NAMES[a]: int(counts.get(a, 0)) for a in Action}


def check_observation_consistency(
    episodes: Sequence[DemoEpisode],
) -> tuple[bool, int, list[dict[str, Any]]]:
    """Verify whether identical observations always map to the same expert action.

    Returns (is_consistent, num_conflicts, sample_conflicts).
    """
    obs_to_actions: dict[bytes, set[int]] = defaultdict(set)
    obs_to_meta: dict[bytes, tuple[str, int]] = {}
    for ep in episodes:
        for t in range(ep.length):
            key = ep.obs[t].astype(np.float32).tobytes()
            obs_to_actions[key].add(int(ep.actions[t]))
            obs_to_meta.setdefault(key, (ep.map_id, t))

    conflicts: list[dict[str, Any]] = []
    for key, acts in obs_to_actions.items():
        if len(acts) > 1:
            mid, step = obs_to_meta[key]
            conflicts.append(
                {
                    "map_id": mid,
                    "step": step,
                    "actions": sorted(ACTION_NAMES[a] for a in acts),
                }
            )
    return (len(conflicts) == 0, len(conflicts), conflicts[:5])


def order_episodes_family_stratified(
    episodes: Sequence[DemoEpisode],
    seed: int,
) -> list[DemoEpisode]:
    """Order episodes strictly interleaved by difficulty and map family.

    Algorithm (Section 1 of spec):
      1. Group episodes by difficulty, then by family_id within each difficulty.
      2. Shuffle family IDs inside each difficulty and episodes inside each family.
      3. Within each difficulty, form a family round-robin queue (maximizing unique families).
      4. Interleave round-robin across sorted difficulties (one from each difficulty per cycle).

    Guarantees:
      - Every prefix of length k has difficulty counts differing by at most 1 (as long as each
        difficulty still has remaining episodes).
      - Subsets are strictly nested: subset(k) is always a prefix of subset(k') for k < k'.
    """
    rng = np.random.default_rng(seed)
    by_diff_fam: dict[str, dict[str, list[DemoEpisode]]] = defaultdict(lambda: defaultdict(list))
    for ep in episodes:
        by_diff_fam[ep.difficulty][ep.family_id].append(ep)

    diff_names = sorted(by_diff_fam.keys())
    rng.shuffle(diff_names)

    diff_queues: list[list[DemoEpisode]] = []
    for diff in diff_names:
        fam_map = by_diff_fam[diff]
        fids = list(fam_map.keys())
        rng.shuffle(fids)
        for fid in fids:
            rng.shuffle(fam_map[fid])

        queue: list[DemoEpisode] = []
        round_idx = 0
        while True:
            added = False
            for fid in fids:
                bucket = fam_map[fid]
                if round_idx < len(bucket):
                    queue.append(bucket[round_idx])
                    added = True
            if not added:
                break
            round_idx += 1
        diff_queues.append(queue)

    ordered: list[DemoEpisode] = []
    idx = 0
    while True:
        added_any = False
        for q in diff_queues:
            if idx < len(q):
                ordered.append(q[idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return ordered


def build_nested_subsets(
    episodes: Sequence[DemoEpisode],
    counts: Sequence[int],
    *,
    seed: int,
) -> dict[int, list[DemoEpisode]]:
    """Build strictly nested episode subsets using a family-stratified random ordering."""
    ordered = order_episodes_family_stratified(episodes, seed=seed)
    subsets: dict[int, list[DemoEpisode]] = {}
    for k in sorted(counts):
        if k > len(ordered):
            raise ValueError(f"Requested {k} demos, but only {len(ordered)} available.")
        subsets[k] = ordered[:k]
    return subsets


def flatten_episodes(
    episodes: Sequence[DemoEpisode],
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate episode observations (float32) and actions (int64) for training."""
    obs = np.concatenate([ep.obs.astype(np.float32) for ep in episodes], axis=0)
    actions = np.concatenate([ep.actions.astype(np.int64) for ep in episodes], axis=0)
    return obs, actions
