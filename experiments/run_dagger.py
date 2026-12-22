"""Experiment E4: Compare DAgger against plain BC at equal expert label counts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atlas.env import TaskConfig, load_split
from atlas.imitation import (
    build_nested_subsets,
    flatten_episodes,
    load_demos,
    make_bc_agent,
    run_dagger,
    train_bc,
)
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard
from atlas.utils.eval import evaluate_agents, map_level_bootstrap_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run E4 DAgger vs plain BC comparison.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation.yaml"))
    return parser.parse_args()


def _count_episodes_for_labels(episodes: list, target_labels: int) -> int:
    total = 0
    for idx, ep in enumerate(episodes, start=1):
        total += ep.length
        if total >= target_labels:
            return idx
    return len(episodes)


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    configure_runtime(cpu_threads=int(cfg.get("cpu_threads", 4)))
    stop_guard = start_memory_guard(limit_gb=float(cfg.get("memory_limit_gb", 9.0)))

    try:
        split_dir = Path(cfg["split_dir"])
        demo_dir = Path(cfg["demo_dir"])
        include_phase = bool(cfg.get("include_hazard_phase", True))
        task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))

        train_maps = load_split(split_dir, "train")
        val_maps = load_split(split_dir, "val")
        test_maps = load_split(split_dir, "test")
        episodes, _ = load_demos(demo_dir)

        dg_cfg = cfg["dagger"]
        init_k = int(dg_cfg.get("init_episodes", 50))
        rounds = int(dg_cfg.get("rounds", 3))
        labels_per_round = int(dg_cfg.get("labels_per_round", 600))
        seeds = [int(s) for s in dg_cfg.get("seeds", [0, 1, 2, 3, 4])]
        grad_steps = int(dg_cfg.get("fixed_grad_steps", 1000))
        eval_every = int(dg_cfg.get("eval_every_steps", 250))

        out_dir = Path(cfg["outputs"]["dagger_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        rows: list[dict] = []
        ep_rows: list[pd.DataFrame] = []

        for seed in seeds:
            nested_init = build_nested_subsets(episodes, [init_k], seed=seed)[init_k]
            print(f"[DAgger seed={seed}] running {rounds} rounds from {init_k} init episodes...")
            dg_final, dg_history = run_dagger(
                init_episodes=nested_init,
                train_maps=train_maps,
                val_maps=val_maps,
                task=task,
                include_hazard_phase=include_phase,
                rounds=rounds,
                labels_per_round=labels_per_round,
                seed=seed,
                fixed_grad_steps=grad_steps,
                eval_every_steps=eval_every,
            )
            total_labels = dg_history[-1].total_labels
            print(
                f"  DAgger finished: total_labels={total_labels}, "
                f"final val_sr={dg_history[-1].val_success * 100:.1f}%"
            )

            # Match total expert label budget with plain BC using the same family-stratified order.
            ordered_all = build_nested_subsets(episodes, [len(episodes)], seed=seed)[len(episodes)]
            matched_k = _count_episodes_for_labels(ordered_all, total_labels)
            bc_eps = ordered_all[:matched_k]
            bc_obs, bc_act = flatten_episodes(bc_eps)
            bc_res = train_bc(
                obs=bc_obs,
                actions=bc_act,
                env_template_maps=train_maps,
                val_maps=val_maps,
                task=task,
                include_hazard_phase=include_phase,
                seed=seed,
                fixed_grad_steps=grad_steps,
                eval_every_steps=eval_every,
            )

            for method, model, n_labels in [
                ("dagger", dg_final.model, total_labels),
                ("bc_matched_labels", bc_res.model, int(len(bc_act))),
            ]:
                ep_df, _, _ = evaluate_agents(
                    agents={method: lambda _, m=model, n=method: make_bc_agent(m, name=n)},
                    maps=test_maps,
                    seeds=[seed],
                    task=task,
                    include_hazard_phase=include_phase,
                )
                ep_df["method"] = method
                ep_df["total_labels"] = n_labels
                ep_rows.append(ep_df)
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "total_labels": n_labels,
                        "test_success": float(ep_df["success"].mean()),
                        "peak_rss_gb": round(max(dg_final.peak_rss_gb, bc_res.peak_rss_gb), 3),
                    }
                )

        runs_df = pd.DataFrame(rows)
        all_ep_df = pd.concat(ep_rows, ignore_index=True)
        runs_df.to_csv(out_dir / "runs.csv", index=False)
        all_ep_df.to_csv(out_dir / "episodes.csv", index=False)

        summary_rows = []
        for method, grp in all_ep_df.groupby("method"):
            seed_sr = runs_df[runs_df["method"] == method]["test_success"]
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
            summary_rows.append(
                {
                    "method": method,
                    "avg_labels": float(
                        runs_df[runs_df["method"] == method]["total_labels"].mean()
                    ),
                    "test_success_mean": float(grp["success"].mean()),
                    "test_success_std": float(seed_sr.std(ddof=1)) if len(seed_sr) > 1 else 0.0,
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                }
            )
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(out_dir / "summary.csv", index=False)

        # Quick bar plot
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        x = np.arange(len(summary_df))
        vals = summary_df["test_success_mean"] * 100.0
        err_lo = vals - summary_df["boot_ci_low"] * 100.0
        err_hi = summary_df["boot_ci_high"] * 100.0 - vals
        ax.bar(x, vals, yerr=[err_lo, err_hi], capsize=5, color=["#2563eb", "#0f766e"])
        ax.set_xticks(x)
        ax.set_xticklabels(summary_df["method"].tolist())
        ax.set_ylabel("Test Success Rate (%)")
        ax.set_ylim(0, 105)
        ax.set_title("ATLAS E4: DAgger vs Plain BC (Matched Expert Labels)")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(out_dir / "e4_dagger_vs_bc.png", dpi=160)
        plt.close(fig)

        print("\n=== E4 DAgger vs Plain BC Summary ===")
        print(summary_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
