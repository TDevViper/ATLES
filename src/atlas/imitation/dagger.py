"""Fixed DAgger loop: balanced maps, sampled rollouts, dedup, caps, mixing, fresh horizon."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from atlas.env.astar import solve_expert
from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import MapSpec, TaskConfig
from atlas.imitation.bc import BCTrainResult, _quick_rollout_success, train_bc
from atlas.imitation.demos import DemoEpisode, flatten_episodes


@dataclass
class DAggerRoundResult:
    """Diagnostics for one fixed DAgger aggregation round."""

    round_idx: int
    total_labels: int
    new_labels_added: int
    distinct_maps_total: int
    skipped_unlabelable: int
    learner_expert_agreement: float
    rollout_timeout_rate: float
    val_success: float
    train_acc: float
    peak_rss_gb: float
    expert_mix_prob: float
    model: object


def _sample_balanced_maps(
    maps: Sequence[MapSpec],
    n_maps: int,
    rng: np.random.Generator,
) -> list[MapSpec]:
    by_diff: dict[str, list[MapSpec]] = defaultdict(list)
    for m in maps:
        by_diff[m.difficulty.value].append(m)
    diffs = sorted(by_diff.keys())
    for d in diffs:
        rng.shuffle(by_diff[d])

    selected: list[MapSpec] = []
    idx = 0
    while len(selected) < n_maps:
        added = False
        for d in diffs:
            if idx < len(by_diff[d]) and len(selected) < n_maps:
                selected.append(by_diff[d][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def _collect_dagger_round(
    model: object,
    maps: Sequence[MapSpec],
    *,
    task: TaskConfig,
    include_hazard_phase: bool,
    expert_mix_prob: float,
    max_labels_per_ep: int = 15,
    max_labels_per_map: int = 30,
    max_state_revisits: int = 3,
    seen_global: set[tuple[str, bytes]] | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int], list[str]]:
    """Roll out learner across balanced train maps, dedup states, prioritize disagreements.

    Uses a FRESH oracle planning horizon (`max_time_steps=task.max_steps`) keeping exact
    (agent_pos, has_key, open_doors_mask, start_tick) so late stuck states are still labeled!
    """
    rng = np.random.default_rng(seed)
    env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=include_hazard_phase)
    global_dedup = seen_global if seen_global is not None else set()

    obs_buf: list[np.ndarray] = []
    act_buf: list[int] = []
    maps_labeled: list[str] = []

    total_visited = 0
    agreements = 0
    unlabelable = 0
    timeouts = 0
    per_map_added: Counter[str] = Counter()

    for idx, spec in enumerate(maps):
        oracle_len = max(4, int(spec.astar_steps or 10))
        ep_step_cap = min(task.max_steps, 2 * oracle_len)

        obs, _ = env.reset(seed=int(seed * 1000 + idx), options={"map_index": idx})
        state_visits: Counter[tuple] = Counter()
        candidates: list[tuple[int, bytes, np.ndarray, int]] = []  # (is_agree, key, obs, exp_act)

        terminated = False
        truncated = False
        hit_timeout = False

        while not (terminated or truncated):
            state_key = (env.agent_pos, env.has_key, env.open_doors_mask, env.hazard_positions)
            state_visits[state_key] += 1
            if state_visits[state_key] > max_state_revisits or env.steps >= ep_step_cap:
                hit_timeout = True
                break

            # Query oracle with FRESH horizon at exact mid-episode state + hazard tick!
            oracle = solve_expert(
                spec,
                avoid_traps=True,
                start_override=env.agent_pos,
                has_key_start=env.has_key,
                open_doors_mask_start=env.open_doors_mask,
                start_tick=env.steps,
                max_time_steps=task.max_steps,
            )

            # Learner action (sampled, loop breaker OFF)
            pred_arr, _ = model.predict(obs, deterministic=False)  # type: ignore[attr-defined]
            learner_act = int(np.asarray(pred_arr).item())

            if oracle.solvable and oracle.actions:
                exp_act = int(oracle.actions[0])
                total_visited += 1
                is_agree = int(learner_act == exp_act)
                agreements += is_agree
                obs_f32 = obs.astype(np.float32, copy=True)
                dedup_key = (spec.map_id, obs_f32.tobytes())
                if dedup_key not in global_dedup:
                    candidates.append((is_agree, dedup_key[1], obs_f32, exp_act))
                # Expert mixing probability for rollout control
                exec_act = exp_act if rng.random() < expert_mix_prob else learner_act
            else:
                unlabelable += 1
                exec_act = learner_act

            obs, _, terminated, truncated, _ = env.step(exec_act)

        if truncated or hit_timeout:
            timeouts += 1

        # Deduplicate within episode & prioritize DISAGREEMENTS (is_agree == 0 first!)
        rng.shuffle(candidates)
        candidates.sort(key=lambda item: item[0])
        ep_added = 0
        for _, obs_bytes, obs_f32, exp_act in candidates:
            if ep_added >= max_labels_per_ep or per_map_added[spec.map_id] >= max_labels_per_map:
                break
            dkey = (spec.map_id, obs_bytes)
            if dkey in global_dedup:
                continue
            global_dedup.add(dkey)
            obs_buf.append(obs_f32)
            act_buf.append(exp_act)
            ep_added += 1
            per_map_added[spec.map_id] += 1
        if ep_added > 0:
            maps_labeled.append(spec.map_id)

    stats: dict[str, float | int] = {
        "skipped_unlabelable": unlabelable,
        "learner_expert_agreement": agreements / max(1, total_visited),
        "rollout_timeout_rate": timeouts / max(1, len(maps)),
    }
    if not obs_buf:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64), stats, []
    return (
        np.asarray(obs_buf, dtype=np.float32),
        np.asarray(act_buf, dtype=np.int64),
        stats,
        maps_labeled,
    )


def run_dagger(
    *,
    init_episodes: Sequence[DemoEpisode],
    train_maps: Sequence[MapSpec],
    val_maps: Sequence[MapSpec],
    task: TaskConfig | None = None,
    include_hazard_phase: bool = True,
    rounds: int = 5,
    maps_per_round: int = 100,
    expert_mix_start: float = 0.5,
    expert_mix_end: float = 0.0,
    max_labels_per_ep: int = 15,
    max_labels_per_map: int = 30,
    max_state_revisits: int = 3,
    seed: int = 0,
    arch: str = "agent_vin",
    channels: int = 32,
    n_layers: int = 6,
    features_dim: int = 64,
    lr: float = 1e-3,
    fixed_grad_steps: int = 600,
    eval_every_steps: int = 600,
) -> tuple[BCTrainResult, list[DAggerRoundResult]]:
    """Run fixed DAgger with balanced maps, dedup, caps, mixing, and fresh oracle horizon."""
    env_task = task if task is not None else TaskConfig()
    obs_all, act_all = flatten_episodes(init_episodes)
    seen_global: set[tuple[str, bytes]] = set()
    distinct_maps: set[str] = set()
    for ep in init_episodes:
        distinct_maps.add(ep.map_id)
        for t in range(ep.length):
            seen_global.add((ep.map_id, ep.obs[t].astype(np.float32).tobytes()))

    history: list[DAggerRoundResult] = []
    # Train initial BC with FIXED step count (no val double-dipping!).
    res = train_bc(
        obs=obs_all,
        actions=act_all,
        env_template_maps=train_maps,
        val_maps=(),
        task=env_task,
        include_hazard_phase=include_hazard_phase,
        seed=seed,
        arch=arch,
        channels=channels,
        n_layers=n_layers,
        features_dim=features_dim,
        lr=lr,
        fixed_grad_steps=fixed_grad_steps,
        eval_every_steps=eval_every_steps,
    )
    init_val_sr = _quick_rollout_success(
        res.model, val_maps, task=env_task, include_hazard_phase=include_hazard_phase
    )
    history.append(
        DAggerRoundResult(
            round_idx=0,
            total_labels=int(len(act_all)),
            new_labels_added=0,
            distinct_maps_total=len(distinct_maps),
            skipped_unlabelable=0,
            learner_expert_agreement=float("nan"),
            rollout_timeout_rate=float("nan"),
            val_success=init_val_sr,
            train_acc=res.final_train_acc,
            peak_rss_gb=res.peak_rss_gb,
            expert_mix_prob=expert_mix_start,
            model=res.model,
        )
    )

    for r in range(1, rounds + 1):
        frac = (r - 1) / max(1, rounds - 1) if rounds > 1 else 1.0
        mix_p = expert_mix_start + frac * (expert_mix_end - expert_mix_start)
        rng = np.random.default_rng(seed * 1000 + r)
        round_maps = _sample_balanced_maps(train_maps, maps_per_round, rng)

        new_obs, new_act, stats, labeled_maps = _collect_dagger_round(
            res.model,
            round_maps,
            task=env_task,
            include_hazard_phase=include_hazard_phase,
            expert_mix_prob=mix_p,
            max_labels_per_ep=max_labels_per_ep,
            max_labels_per_map=max_labels_per_map,
            max_state_revisits=max_state_revisits,
            seen_global=seen_global,
            seed=seed * 100 + r,
        )
        if len(new_act) == 0:
            break

        obs_all = np.concatenate([obs_all, new_obs], axis=0)
        act_all = np.concatenate([act_all, new_act], axis=0)
        distinct_maps.update(labeled_maps)

        res = train_bc(
            obs=obs_all,
            actions=act_all,
            env_template_maps=train_maps,
            val_maps=(),
            task=env_task,
            include_hazard_phase=include_hazard_phase,
            seed=seed,
            arch=arch,
            channels=channels,
            n_layers=n_layers,
            features_dim=features_dim,
            lr=lr,
            fixed_grad_steps=fixed_grad_steps,
            eval_every_steps=eval_every_steps,
        )
        val_sr = _quick_rollout_success(
            res.model, val_maps, task=env_task, include_hazard_phase=include_hazard_phase
        )
        history.append(
            DAggerRoundResult(
                round_idx=r,
                total_labels=int(len(act_all)),
                new_labels_added=int(len(new_act)),
                distinct_maps_total=len(distinct_maps),
                skipped_unlabelable=int(stats["skipped_unlabelable"]),
                learner_expert_agreement=float(stats["learner_expert_agreement"]),
                rollout_timeout_rate=float(stats["rollout_timeout_rate"]),
                val_success=val_sr,
                train_acc=res.final_train_acc,
                peak_rss_gb=res.peak_rss_gb,
                expert_mix_prob=mix_p,
                model=res.model,
            )
        )

    return res, history
