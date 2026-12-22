"""DAgger (Dataset Aggregation) loop using the deterministic A* oracle."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from atlas.env.astar import solve_expert
from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import MapSpec, TaskConfig
from atlas.imitation.bc import BCTrainResult, train_bc
from atlas.imitation.demos import DemoEpisode, flatten_episodes


@dataclass
class DAggerRoundResult:
    """Summary of one DAgger aggregation round."""

    round_idx: int
    total_labels: int
    new_labels_added: int
    val_success: float
    train_acc: float
    peak_rss_gb: float
    model: object


def _collect_dagger_labels(
    model: object,
    maps: Sequence[MapSpec],
    *,
    task: TaskConfig,
    include_hazard_phase: bool,
    max_new_labels: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out the current learner on train maps and query the oracle at visited states."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(maps))
    rng.shuffle(order)

    env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=include_hazard_phase)
    obs_buf: list[np.ndarray] = []
    act_buf: list[int] = []

    for idx in order:
        if len(act_buf) >= max_new_labels:
            break
        spec = maps[int(idx)]
        obs, _ = env.reset(seed=int(seed + idx), options={"map_index": int(idx)})
        terminated = False
        truncated = False

        while not (terminated or truncated) and len(act_buf) < max_new_labels:
            # Query exact oracle from the learner's current state (and current hazard tick!).
            oracle = solve_expert(
                spec,
                avoid_traps=True,
                start_override=env.agent_pos,
                has_key_start=env.has_key,
                open_doors_mask_start=env.open_doors_mask,
                start_tick=env.steps,
                max_time_steps=max(1, task.max_steps - env.steps),
            )
            if oracle.solvable and oracle.actions:
                obs_buf.append(obs.astype(np.float32, copy=True))
                act_buf.append(int(oracle.actions[0]))

            pred_action, _ = model.predict(obs, deterministic=True)  # type: ignore[attr-defined]
            obs, _, terminated, truncated, _ = env.step(int(np.asarray(pred_action).item()))

    if not obs_buf:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.asarray(obs_buf, dtype=np.float32), np.asarray(act_buf, dtype=np.int64)


def run_dagger(
    *,
    init_episodes: Sequence[DemoEpisode],
    train_maps: Sequence[MapSpec],
    val_maps: Sequence[MapSpec],
    task: TaskConfig | None = None,
    include_hazard_phase: bool = True,
    rounds: int = 3,
    labels_per_round: int = 500,
    seed: int = 0,
    lr: float = 1e-3,
    fixed_grad_steps: int = 1000,
    eval_every_steps: int = 200,
) -> tuple[BCTrainResult, list[DAggerRoundResult]]:
    """Run DAgger starting from `init_episodes`, aggregating oracle-corrected states."""
    env_task = task if task is not None else TaskConfig()
    obs_all, act_all = flatten_episodes(init_episodes)
    history: list[DAggerRoundResult] = []

    res = train_bc(
        obs=obs_all,
        actions=act_all,
        env_template_maps=train_maps,
        val_maps=val_maps,
        task=env_task,
        include_hazard_phase=include_hazard_phase,
        seed=seed,
        lr=lr,
        fixed_grad_steps=fixed_grad_steps,
        eval_every_steps=eval_every_steps,
    )
    history.append(
        DAggerRoundResult(
            round_idx=0,
            total_labels=int(len(act_all)),
            new_labels_added=0,
            val_success=res.best_val_success,
            train_acc=res.final_train_acc,
            peak_rss_gb=res.peak_rss_gb,
            model=res.model,
        )
    )

    for r in range(1, rounds + 1):
        new_obs, new_act = _collect_dagger_labels(
            res.model,
            train_maps,
            task=env_task,
            include_hazard_phase=include_hazard_phase,
            max_new_labels=labels_per_round,
            seed=seed * 100 + r,
        )
        if len(new_act) == 0:
            break
        obs_all = np.concatenate([obs_all, new_obs], axis=0)
        act_all = np.concatenate([act_all, new_act], axis=0)

        res = train_bc(
            obs=obs_all,
            actions=act_all,
            env_template_maps=train_maps,
            val_maps=val_maps,
            task=env_task,
            include_hazard_phase=include_hazard_phase,
            seed=seed,
            lr=lr,
            fixed_grad_steps=fixed_grad_steps,
            eval_every_steps=eval_every_steps,
        )
        history.append(
            DAggerRoundResult(
                round_idx=r,
                total_labels=int(len(act_all)),
                new_labels_added=int(len(new_act)),
                val_success=res.best_val_success,
                train_acc=res.final_train_acc,
                peak_rss_gb=res.peak_rss_gb,
                model=res.model,
            )
        )

    return res, history
