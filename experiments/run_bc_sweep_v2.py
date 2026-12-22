"""Clean v2 BC sweep: E1/E3/E5 on val ONLY with fixed step count (no val double-dipping)."""

from __future__ import annotations

import argparse
from collections import defaultdict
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
    train_bc,
    verify_demo_leakage,
)
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard
from atlas.utils.eval import evaluate_agents, map_level_bootstrap_ci


def _sample_balanced_seen_maps(sub_eps: list, map_by_id: dict, per_diff: int = 30) -> list:
    by_diff: dict[str, list] = defaultdict(list)
    for ep in sub_eps:
        if ep.map_id in map_by_id:
            by_diff[ep.difficulty].append(map_by_id[ep.map_id])
    seen = []
    for d in sorted(by_diff):
        seen.extend(by_diff[d][:per_diff])
    return seen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stratified v2 BC sweep on val only.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation_v2.yaml"))
    return parser.parse_args()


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
        dev_test_maps = load_split(split_dir, "dev_test")
        map_by_id = {m.map_id: m for m in train_maps}

        episodes, meta = load_demos(demo_dir)
        verify_demo_leakage(episodes, val_maps, dev_test_maps)
        print(
            f"Loaded {len(episodes)} demos from {demo_dir} "
            f"(phase={meta.get('include_hazard_phase')}, diffs={meta.get('difficulty_counts')})"
        )

        bc_cfg = cfg["bc"]
        counts = [int(c) for c in bc_cfg["demo_counts"]]
        seeds = [int(s) for s in bc_cfg["seeds"]]
        fixed_steps = int(bc_cfg["fixed_grad_steps"])
        out_dir = Path(cfg["outputs"]["sweep_dir"])
        ckpt_dir = Path(cfg["outputs"]["checkpoints_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        run_rows: list[dict] = []
        ep_chunks: list[pd.DataFrame] = []

        for seed in seeds:
            nested = build_nested_subsets(episodes, counts, seed=seed)
            for k in counts:
                sub_eps = nested[k]
                obs, act = flatten_episodes(sub_eps)
                ckpt_path = ckpt_dir / f"bc_v2_n{k}_seed{seed}.zip"
                print(
                    f"[seed={seed} | k={k:4d} | states={len(act):5d} | "
                    f"fams={len({e.family_id for e in sub_eps}):3d}] training ({fixed_steps} steps)"
                )

                # val_maps=() guarantees ZERO checkpoint selection / double-dipping on val!
                res = train_bc(
                    obs=obs,
                    actions=act,
                    env_template_maps=train_maps,
                    val_maps=(),
                    task=task,
                    include_hazard_phase=include_phase,
                    seed=seed,
                    arch=str(bc_cfg.get("arch", "agent_vin")),
                    channels=int(bc_cfg.get("channels", 32)),
                    n_layers=int(bc_cfg.get("n_layers", 6)),
                    features_dim=int(bc_cfg.get("features_dim", 64)),
                    lr=float(bc_cfg.get("lr", 1e-3)),
                    weight_decay=float(bc_cfg.get("weight_decay", 1e-5)),
                    entropy_coef=float(bc_cfg.get("entropy_coef", 0.001)),
                    batch_size=int(bc_cfg.get("batch_size", 256)),
                    fixed_grad_steps=fixed_steps,
                    eval_every_steps=fixed_steps,
                    use_class_weights=bool(bc_cfg.get("use_class_weights", True)),
                    device=str(bc_cfg.get("device", "cpu")),
                    save_path=ckpt_path,
                )

                # E3 fix: "seen" = exact training subset maps balanced across all 4 difficulties.
                seen_maps = _sample_balanced_seen_maps(sub_eps, map_by_id, per_diff=30)
                for split_name, split_maps in [("seen_subset", seen_maps), ("val", val_maps)]:
                    ep_df, _, _ = evaluate_agents(
                        agents={
                            f"bc_n{k}": lambda _, m=res.model, n=f"bc_n{k}": make_bc_agent(
                                m, name=n, deterministic=True
                            )
                        },
                        maps=split_maps,
                        seeds=[seed],
                        task=task,
                        include_hazard_phase=include_phase,
                    )
                    ep_df["n_demos"] = k
                    ep_df["train_seed"] = seed
                    ep_df["eval_split"] = split_name
                    ep_df["inference_mode"] = "argmax"
                    ep_chunks.append(ep_df)
                    run_rows.append(
                        {
                            "n_demos": k,
                            "seed": seed,
                            "eval_split": split_name,
                            "n_labeled_states": int(len(act)),
                            "n_families": len({e.family_id for e in sub_eps}),
                            "train_acc": res.final_train_acc,
                            "success_rate": float(ep_df["success"].mean()),
                            "timeout_rate": float(
                                (ep_df["termination_reason"] == "timeout").mean()
                            ),
                            "peak_rss_gb": round(res.peak_rss_gb, 3),
                        }
                    )
                pd.DataFrame(run_rows).to_csv(out_dir / "runs_progress.csv", index=False)

        all_ep_df = pd.concat(ep_chunks, ignore_index=True)
        runs_df = pd.DataFrame(run_rows)
        all_ep_df.to_csv(out_dir / "episodes.csv", index=False)
        runs_df.to_csv(out_dir / "runs.csv", index=False)

        agg_rows = []
        for (split_name, k), grp in all_ep_df.groupby(["eval_split", "n_demos"]):
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42 + int(k))
            sr_seeds = runs_df[
                (runs_df["eval_split"] == split_name) & (runs_df["n_demos"] == k)
            ]["success_rate"]
            pr_succ = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            agg_rows.append(
                {
                    "eval_split": split_name,
                    "n_demos": int(k),
                    "success_mean": float(grp["success"].mean()),
                    "success_std": float(sr_seeds.std(ddof=1)) if len(sr_seeds) > 1 else 0.0,
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "timeout_rate": float((grp["termination_reason"] == "timeout").mean()),
                    "trap_rate": float(grp["hit_trap"].mean()),
                    "hazard_rate": float(grp["hit_hazard"].mean()),
                    "path_ratio_succ_mean": float(pr_succ.mean()) if len(pr_succ) > 0 else np.nan,
                    "peak_rss_gb": float(runs_df["peak_rss_gb"].max()),
                }
            )
        agg_df = pd.DataFrame(agg_rows).sort_values(["eval_split", "n_demos"])
        agg_df.to_csv(out_dir / "summary_overall.csv", index=False)

        diff_rows = []
        for (split_name, k, diff), grp in all_ep_df.groupby(
            ["eval_split", "n_demos", "difficulty"]
        ):
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=100 + int(k))
            diff_rows.append(
                {
                    "eval_split": split_name,
                    "n_demos": int(k),
                    "difficulty": diff,
                    "success_rate_mean": float(grp["success"].mean()),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                }
            )
        diff_df = pd.DataFrame(diff_rows)
        diff_df.to_csv(out_dir / "summary_by_difficulty.csv", index=False)

        # Plot E1/E3 curve (val only + seen subset, baselines as horizontal lines)
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        for split_name, style, color, label in [
            ("seen_subset", "--", "#64748b", "BC raw argmax (seen subset, balanced)"),
            ("val", "-", "#2563eb", "BC raw argmax (unseen val)"),
        ]:
            sub = agg_df[agg_df["eval_split"] == split_name].sort_values("n_demos")
            ax.plot(
                sub["n_demos"],
                sub["success_mean"] * 100.0,
                linestyle=style,
                marker="o",
                linewidth=2.0,
                color=color,
                label=label,
            )
            if split_name == "val":
                ax.fill_between(
                    sub["n_demos"],
                    sub["boot_ci_low"] * 100.0,
                    sub["boot_ci_high"] * 100.0,
                    color=color,
                    alpha=0.18,
                    label="val 95% map-boot CI",
                )

        baselines_csv = Path(cfg["outputs"]["baselines_summary"])
        if baselines_csv.exists():
            macro = pd.read_csv(baselines_csv).groupby("agent")["success_rate_mean"].mean()
            for agent_name, color, ls, lbl in [
                ("astar", "#16a34a", "-.", "A* oracle (space-time)"),
                ("rule", "#f59e0b", "--", "Rule agent (dev_test)"),
                ("random", "#dc2626", ":", "Random (dev_test)"),
            ]:
                if agent_name in macro.index:
                    v = float(macro[agent_name]) * 100.0
                    ax.axhline(
                        v, color=color, linestyle=ls, linewidth=1.2, label=f"{lbl} ({v:.1f}%)"
                    )

        ax.set_xscale("log")
        ax.set_xticks(counts)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("Difficulty-Stratified Demonstration Episodes (log scale)")
        ax.set_ylabel("Raw argmax Rollout Success Rate (%)")
        ax.set_ylim(-3, 105)
        ax.set_title("ATLAS E1/E3 v2: BC Sweep on Unseen Val (5 seeds, fixed 600 steps)")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "e1_demo_curve_v2.png", dpi=160)
        plt.close(fig)

        print("\n=== E1/E3 v2 Summary (Raw argmax, Val + Balanced Seen Subset) ===")
        print(agg_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
