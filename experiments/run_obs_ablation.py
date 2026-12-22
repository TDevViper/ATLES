"""Experiment E6: Observation ablation with vs without hazard phase/direction channels."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atlas.env import Difficulty, TaskConfig, load_split
from atlas.imitation import (
    build_nested_subsets,
    check_observation_consistency,
    flatten_episodes,
    generate_expert_demos,
    make_bc_agent,
    train_bc,
)
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard
from atlas.utils.eval import evaluate_agents, map_level_bootstrap_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run E6 hazard phase channel ablation.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    configure_runtime(cpu_threads=int(cfg.get("cpu_threads", 4)))
    stop_guard = start_memory_guard(limit_gb=float(cfg.get("memory_limit_gb", 9.0)))

    try:
        split_dir = Path(cfg["split_dir"])
        task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))
        ab_cfg = cfg["obs_ablation"]
        n_demos = int(ab_cfg.get("demo_episodes", 150))
        seeds = [int(s) for s in ab_cfg.get("seeds", [0, 1, 2, 3, 4])]
        grad_steps = int(ab_cfg.get("fixed_grad_steps", 1000))
        eval_every = int(ab_cfg.get("eval_every_steps", 250))

        train_hz = [
            m for m in load_split(split_dir, "train") if m.difficulty == Difficulty.MOVING_HAZARDS
        ]
        val_hz = [
            m for m in load_split(split_dir, "val") if m.difficulty == Difficulty.MOVING_HAZARDS
        ]
        test_hz = [
            m for m in load_split(split_dir, "test") if m.difficulty == Difficulty.MOVING_HAZARDS
        ]

        out_dir = Path(cfg["outputs"]["ablation_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        ep_chunks = []

        for include_phase, label in [(False, "no_phase_9ch"), (True, "with_phase_11ch")]:
            demos, _ = generate_expert_demos(
                train_hz,
                task=task,
                include_hazard_phase=include_phase,
                max_steps=task.max_steps,
            )
            consistent, n_conflicts, _ = check_observation_consistency(demos)
            print(
                f"[E6 {label}] demos={len(demos)}, obs_consistent={consistent}, "
                f"conflicts={n_conflicts}"
            )
            use_k = min(n_demos, len(demos))
            for seed in seeds:
                sub = build_nested_subsets(demos, [use_k], seed=seed)[use_k]
                obs, act = flatten_episodes(sub)
                res = train_bc(
                    obs=obs,
                    actions=act,
                    env_template_maps=train_hz,
                    val_maps=val_hz,
                    task=task,
                    include_hazard_phase=include_phase,
                    seed=seed,
                    fixed_grad_steps=grad_steps,
                    eval_every_steps=eval_every,
                )
                ep_df, _, _ = evaluate_agents(
                    agents={label: lambda _, m=res.model, n=label: make_bc_agent(m, name=n)},
                    maps=test_hz,
                    seeds=[seed],
                    task=task,
                    include_hazard_phase=include_phase,
                )
                ep_df["variant"] = label
                ep_chunks.append(ep_df)
                rows.append(
                    {
                        "variant": label,
                        "include_hazard_phase": include_phase,
                        "seed": seed,
                        "obs_conflicts": n_conflicts,
                        "train_acc": res.final_train_acc,
                        "test_success": float(ep_df["success"].mean()),
                        "hazard_hit_rate": float(ep_df["hit_hazard"].mean()),
                        "peak_rss_gb": round(res.peak_rss_gb, 3),
                    }
                )

        runs_df = pd.DataFrame(rows)
        all_ep_df = pd.concat(ep_chunks, ignore_index=True)
        runs_df.to_csv(out_dir / "runs.csv", index=False)
        all_ep_df.to_csv(out_dir / "episodes.csv", index=False)

        summary_rows = []
        for variant, grp in all_ep_df.groupby("variant"):
            rgrp = runs_df[runs_df["variant"] == variant]
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
            summary_rows.append(
                {
                    "variant": variant,
                    "obs_conflicts": int(rgrp["obs_conflicts"].iloc[0]),
                    "train_acc_mean": float(rgrp["train_acc"].mean()),
                    "test_success_mean": float(grp["success"].mean()),
                    "test_success_std": float(rgrp["test_success"].std(ddof=1)),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "hazard_hit_rate_mean": float(grp["hit_hazard"].mean()),
                }
            )
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(out_dir / "summary.csv", index=False)

        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        x = np.arange(len(summary_df))
        vals = summary_df["test_success_mean"] * 100.0
        err_lo = vals - summary_df["boot_ci_low"] * 100.0
        err_hi = summary_df["boot_ci_high"] * 100.0 - vals
        ax.bar(x, vals, yerr=[err_lo, err_hi], capsize=5, color=["#94a3b8", "#2563eb"])
        ax.set_xticks(x)
        ax.set_xticklabels(summary_df["variant"].tolist())
        ax.set_ylabel("Moving-Hazards Test Success (%)")
        ax.set_ylim(0, 105)
        ax.set_title("ATLAS E6: Hazard Phase Channel Ablation")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(out_dir / "e6_phase_ablation.png", dpi=160)
        plt.close(fig)

        print("\n=== E6 Observation Ablation Summary (moving_hazards) ===")
        print(summary_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
