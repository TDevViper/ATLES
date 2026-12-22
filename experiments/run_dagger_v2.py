"""Run fixed DAgger (Section 3 of spec) vs labeled-state-matched plain BC on val."""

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
from atlas.utils.eval import evaluate_agents, map_level_bootstrap_ci, paired_map_bootstrap_diff_ci


def _prefix_matching_states(episodes: list, target_states: int) -> list:
    out = []
    total = 0
    for ep in episodes:
        out.append(ep)
        total += ep.length
        if total >= target_states:
            break
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed DAgger vs matched BC on val.")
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
        episodes, _ = load_demos(demo_dir)

        bc_cfg = cfg["bc"]
        dg_cfg = cfg["dagger"]
        init_k = int(dg_cfg["init_episodes"])
        rounds = int(dg_cfg["rounds"])
        seeds = [int(s) for s in dg_cfg["seeds"]]
        fixed_steps = int(bc_cfg["fixed_grad_steps"])
        out_dir = Path(cfg["outputs"]["dagger_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        round_logs: list[dict] = []
        run_rows: list[dict] = []
        ep_chunks: list[pd.DataFrame] = []

        for seed in seeds:
            ordered_all = build_nested_subsets(episodes, [len(episodes)], seed=seed)[len(episodes)]
            init_eps = ordered_all[:init_k]
            print(f"[DAgger v2 seed={seed}] init={init_k} eps, {rounds} rounds, fresh horizon...")
            dg_res, hist = run_dagger(
                init_episodes=init_eps,
                train_maps=train_maps,
                val_maps=val_maps,
                task=task,
                include_hazard_phase=include_phase,
                rounds=rounds,
                maps_per_round=int(dg_cfg["maps_per_round"]),
                expert_mix_start=float(dg_cfg["expert_mix_start"]),
                expert_mix_end=float(dg_cfg["expert_mix_end"]),
                max_labels_per_ep=int(dg_cfg["max_labels_per_ep"]),
                max_labels_per_map=int(dg_cfg["max_labels_per_map"]),
                max_state_revisits=int(dg_cfg["max_state_revisits"]),
                seed=seed,
                arch=str(bc_cfg.get("arch", "agent_vin")),
                channels=int(bc_cfg.get("channels", 32)),
                n_layers=int(bc_cfg.get("n_layers", 6)),
                features_dim=int(bc_cfg.get("features_dim", 64)),
                lr=float(bc_cfg.get("lr", 1e-3)),
                fixed_grad_steps=fixed_steps,
                eval_every_steps=fixed_steps,
            )
            for h in hist:
                round_logs.append(
                    {
                        "seed": seed,
                        "round": h.round_idx,
                        "total_labels": h.total_labels,
                        "new_labels": h.new_labels_added,
                        "distinct_maps": h.distinct_maps_total,
                        "skipped_unlabelable": h.skipped_unlabelable,
                        "agreement": h.learner_expert_agreement,
                        "timeout_rate": h.rollout_timeout_rate,
                        "val_success": h.val_success,
                        "expert_mix_prob": h.expert_mix_prob,
                    }
                )
            total_states = hist[-1].total_labels
            dg_maps = hist[-1].distinct_maps_total
            print(
                f"  DAgger done: labels={total_states}, distinct_maps={dg_maps}, "
                f"val_sr={hist[-1].val_success*100:.1f}%, "
                f"agree={hist[-1].learner_expert_agreement*100:.1f}%, "
                f"timeout={hist[-1].rollout_timeout_rate*100:.1f}%"
            )

            # Match total LABELED STATES with full A* episodes from same stratified ordering!
            matched_eps = _prefix_matching_states(ordered_all, total_states)
            bc_obs, bc_act = flatten_episodes(matched_eps)
            bc_maps = len({e.map_id for e in matched_eps})
            bc_res = train_bc(
                obs=bc_obs,
                actions=bc_act,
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
                fixed_grad_steps=fixed_steps,
                eval_every_steps=fixed_steps,
            )

            for method, model, n_states, n_maps in [
                ("dagger_v2", dg_res.model, total_states, dg_maps),
                ("bc_matched_states", bc_res.model, int(len(bc_act)), bc_maps),
            ]:
                ep_df, _, _ = evaluate_agents(
                    agents={method: lambda _, m=model, n=method: make_bc_agent(m, name=n)},
                    maps=val_maps,
                    seeds=[seed],
                    task=task,
                    include_hazard_phase=include_phase,
                )
                ep_df["method"] = method
                ep_df["labeled_states"] = n_states
                ep_df["distinct_maps"] = n_maps
                ep_chunks.append(ep_df)
                run_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "labeled_states": n_states,
                        "distinct_maps": n_maps,
                        "val_success": float(ep_df["success"].mean()),
                    }
                )

        pd.DataFrame(round_logs).to_csv(out_dir / "dagger_rounds.csv", index=False)
        runs_df = pd.DataFrame(run_rows)
        all_ep = pd.concat(ep_chunks, ignore_index=True)
        runs_df.to_csv(out_dir / "runs.csv", index=False)
        all_ep.to_csv(out_dir / "episodes.csv", index=False)

        dg_ep = all_ep[all_ep["method"] == "dagger_v2"]
        bc_ep = all_ep[all_ep["method"] == "bc_matched_states"]
        diff, d_lo, d_hi = paired_map_bootstrap_diff_ci(dg_ep, bc_ep, "success", seed=42)

        summary_rows = []
        for method, grp in all_ep.groupby("method"):
            rgrp = runs_df[runs_df["method"] == method]
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
            summary_rows.append(
                {
                    "method": method,
                    "avg_labeled_states": float(rgrp["labeled_states"].mean()),
                    "avg_distinct_maps": float(rgrp["distinct_maps"].mean()),
                    "val_success_mean": float(grp["success"].mean()),
                    "val_success_std": (
                        float(rgrp["val_success"].std(ddof=1)) if len(rgrp) > 1 else 0.0
                    ),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                }
            )
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(out_dir / "summary.csv", index=False)

        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        x = np.arange(len(summary_df))
        vals = summary_df["val_success_mean"] * 100.0
        ax.bar(
            x,
            vals,
            yerr=[
                vals - summary_df["boot_ci_low"] * 100.0,
                summary_df["boot_ci_high"] * 100.0 - vals,
            ],
            capsize=5,
            color=["#0f766e", "#2563eb"],
        )
        ax.set_xticks(x)
        ax.set_xticklabels(summary_df["method"].tolist())
        ax.set_ylabel("Unseen Val Success (%)")
        ax.set_ylim(0, 105)
        ax.set_title("ATLAS DAgger v2 vs BC (Matched Labeled States)")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(out_dir / "e4_dagger_v2_vs_bc.png", dpi=160)
        plt.close(fig)

        print("\n=== Fixed DAgger v2 vs Matched-State BC (val, 5 seeds) ===")
        print(summary_df.to_string(index=False))
        print(
            f"Paired (DAgger - BC) map-boot 95% CI: "
            f"{diff*100:+.1f}% [{d_lo*100:+.1f}%, {d_hi*100:+.1f}%]"
        )
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
