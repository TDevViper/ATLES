"""Fixed-map, multi-seed evaluation harness with map-level bootstrap CIs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from atlas.baselines.base import Agent
from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import MapSpec, TaskConfig
from atlas.utils.memory import PeakMemoryTracker
from atlas.utils.seeding import derive_seed


def map_level_bootstrap_ci(
    df: pd.DataFrame,
    value_col: str = "success",
    *,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a nonparametric bootstrap CI by resampling unique maps (clusters).

    First averages `value_col` per unique map_id across seeds, then resamples maps
    with replacement so correlated episodes from the same map do not narrow the interval.
    """
    if df.empty:
        return (np.nan, np.nan)
    map_means = df.groupby("map_id", as_index=False)[value_col].mean()[value_col].to_numpy(float)
    n_maps = len(map_means)
    if n_maps == 0:
        return (np.nan, np.nan)
    if n_maps == 1 or np.all(map_means == map_means[0]):
        val = float(map_means[0])
        return (val, val)

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_maps, size=(n_bootstrap, n_maps))
    boot_means = map_means[indices].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return (float(lo), float(hi))


def paired_map_bootstrap_diff_ci(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    value_col: str = "success",
    *,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute paired map-level bootstrap CI for mean(A - B) across the exact same maps."""
    a_map = df_a.groupby("map_id")[value_col].mean()
    b_map = df_b.groupby("map_id")[value_col].mean()
    common = sorted(set(a_map.index) & set(b_map.index))
    if not common:
        return (np.nan, np.nan, np.nan)
    diffs = (a_map.loc[common] - b_map.loc[common]).to_numpy(float)
    point = float(diffs.mean())
    n_maps = len(diffs)
    if n_maps == 1 or np.all(diffs == diffs[0]):
        return (point, point, point)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_maps, size=(n_bootstrap, n_maps))
    boot = diffs[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    return (point, float(lo), float(hi))


def evaluate_agents(
    *,
    agents: dict[str, Callable[[int], Agent]],
    maps: Sequence[MapSpec],
    seeds: Sequence[int],
    task: TaskConfig | None = None,
    include_hazard_phase: bool = True,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
    output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate agents across fixed maps and seeds.

    Returns (episodes_df, per_seed_df, summary_df).
    If output_dir is given, writes episodes.csv, per_seed.csv, summary.csv, and summary.md.
    """
    if not maps:
        raise ValueError("evaluate_agents requires at least one map.")
    if not seeds:
        raise ValueError("evaluate_agents requires at least one seed.")

    env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=include_hazard_phase)
    rows: list[dict[str, Any]] = []

    with PeakMemoryTracker() as mem_tracker:
        for agent_name, factory in agents.items():
            for seed in seeds:
                agent = factory(int(seed))
                for idx, spec in enumerate(maps):
                    ep_seed = derive_seed(int(seed), agent_name, spec.map_id, idx)
                    obs, info = env.reset(seed=ep_seed, options={"map_index": idx})
                    agent.reset(env, obs, info, seed=ep_seed)

                    terminated = False
                    truncated = False
                    while not (terminated or truncated):
                        action = agent.act(obs, env)
                        obs, _, terminated, truncated, info = env.step(action)

                    astar_steps = info.get("astar_steps")
                    path_ratio = (
                        float(info["steps"]) / float(astar_steps)
                        if info["success"] and astar_steps and astar_steps > 0
                        else np.nan
                    )
                    rows.append(
                        {
                            "agent": agent_name,
                            "seed": int(seed),
                            "map_id": info["map_id"],
                            "family_id": info["family_id"],
                            "difficulty": info["difficulty"],
                            "split": info["split"],
                            "success": int(info["success"]),
                            "steps": int(info["steps"]),
                            "astar_steps": astar_steps if astar_steps is not None else np.nan,
                            "path_ratio": path_ratio,
                            "total_reward": float(info["total_reward"]),
                            "termination_reason": info["termination_reason"],
                            "hit_trap": int(info["hit_trap"]),
                            "hit_hazard": int(info["hit_hazard"]),
                            "collected_key": int(info["collected_key"]),
                            "opened_door": int(info["opened_door"]),
                        }
                    )

    episodes_df = pd.DataFrame(rows)
    per_seed_df = episodes_df.groupby(["agent", "difficulty", "seed"], as_index=False).agg(
        n_episodes=("success", "count"),
        success_rate=("success", "mean"),
        mean_steps=("steps", "mean"),
        mean_path_ratio=("path_ratio", "mean"),
        mean_reward=("total_reward", "mean"),
        trap_rate=("hit_trap", "mean"),
        hazard_rate=("hit_hazard", "mean"),
    )

    summary_rows: list[dict[str, Any]] = []
    for (agent_name, difficulty), grp in per_seed_df.groupby(["agent", "difficulty"]):
        ep_grp = episodes_df[
            (episodes_df["agent"] == agent_name) & (episodes_df["difficulty"] == difficulty)
        ]
        n = len(grp)
        sr_mean = float(grp["success_rate"].mean())
        sr_std = float(grp["success_rate"].std(ddof=1)) if n > 1 else 0.0
        if n > 1 and sr_std > 0:
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            sr_ci95 = t_crit * sr_std / float(np.sqrt(n))
        else:
            sr_ci95 = 0.0

        boot_lo, boot_hi = map_level_bootstrap_ci(
            ep_grp,
            value_col="success",
            n_bootstrap=n_bootstrap,
            seed=derive_seed(bootstrap_seed, agent_name, difficulty),
        )

        # Path ratio on successful episodes only (explicitly labelled in summary).
        pr_ep = ep_grp.loc[ep_grp["success"] == 1, "path_ratio"].dropna()
        pr_mean = float(pr_ep.mean()) if len(pr_ep) > 0 else np.nan
        pr_std = float(pr_ep.std(ddof=1)) if len(pr_ep) > 1 else 0.0

        summary_rows.append(
            {
                "agent": agent_name,
                "difficulty": difficulty,
                "n_seeds": n,
                "episodes_per_seed": int(grp["n_episodes"].iloc[0]),
                "success_rate_mean": sr_mean,
                "success_rate_std": sr_std,
                "success_rate_seed_ci95": sr_ci95,
                "success_boot_ci_low": boot_lo,
                "success_boot_ci_high": boot_hi,
                "path_ratio_mean": pr_mean,
                "path_ratio_std": pr_std,
                "n_success_episodes": int((ep_grp["success"] == 1).sum()),
                "reward_mean": float(grp["mean_reward"].mean()),
                "reward_std": float(grp["mean_reward"].std(ddof=1)) if n > 1 else 0.0,
                "trap_rate_mean": float(grp["trap_rate"].mean()),
                "hazard_rate_mean": float(grp["hazard_rate"].mean()),
                "peak_rss_gb": round(mem_tracker.peak_gb, 3),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        episodes_df.to_csv(out / "episodes.csv", index=False)
        per_seed_df.to_csv(out / "per_seed.csv", index=False)
        summary_df.to_csv(out / "summary.csv", index=False)
        (out / "summary.md").write_text(
            format_summary_markdown(summary_df, peak_rss_gb=mem_tracker.peak_gb),
            encoding="utf-8",
        )

    return episodes_df, per_seed_df, summary_df


def format_summary_markdown(summary_df: pd.DataFrame, peak_rss_gb: float | None = None) -> str:
    """Format summary metrics as a Markdown table with map-level bootstrap 95% CIs."""
    header = (
        "| Agent | Difficulty | Seeds | Success (mean ± std, map-boot 95% CI) "
        "| Path Ratio vs Oracle (succ only) | Reward | Trap | Hazard |"
    )
    lines = [
        header,
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for _, row in summary_df.iterrows():
        sr = (
            f"{row['success_rate_mean'] * 100:.1f}% ± {row['success_rate_std'] * 100:.1f}% "
            f"[{row['success_boot_ci_low'] * 100:.1f}%, {row['success_boot_ci_high'] * 100:.1f}%]"
        )
        pr = f"{row['path_ratio_mean']:.2f}x" if pd.notna(row["path_ratio_mean"]) else "—"
        lines.append(
            f"| {row['agent']} | {row['difficulty']} | {int(row['n_seeds'])} | {sr} | "
            f"{pr} | {row['reward_mean']:.3f} | {row['trap_rate_mean'] * 100:.1f}% | "
            f"{row['hazard_rate_mean'] * 100:.1f}% |"
        )
    if peak_rss_gb is not None:
        lines.append("")
        lines.append(f"Peak RSS memory: {peak_rss_gb:.3f} GB")
    return "\n".join(lines) + "\n"
