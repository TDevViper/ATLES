"""Run E1 (demo-count sweep), E3 (seen vs unseen gap), and E5 (per-difficulty breakdown)."""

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
    train_bc,
    verify_demo_leakage,
)
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard
from atlas.utils.eval import evaluate_agents, map_level_bootstrap_ci


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ATLAS Imitation Learning E1/E3/E5 sweep.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation.yaml"))
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Evaluate on val only (during hyperparameter tuning). Run test ONCE at the end.",
    )
    return parser.parse_args()


def _overall_success_and_ci(ep_df: pd.DataFrame, seed: int = 42) -> tuple[float, float, float]:
    sr = float(ep_df["success"].mean())
    lo, hi = map_level_bootstrap_ci(ep_df, "success", seed=seed)
    return sr, lo, hi


def _plot_demo_curve(
    agg_df: pd.DataFrame,
    output_path: Path,
    baselines_csv: Path | None = None,
    ppo_csv: Path | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    # Plot unseen test curve (or val if test skipped)
    target_split = "test" if "test" in agg_df["eval_split"].values else "val"
    for split_name, style, color, label in [
        ("train", "--", "#64748b", "BC (seen train)"),
        ("val", ":", "#0ea5e9", "BC (unseen val)"),
        ("test", "-", "#2563eb", "BC (unseen test)"),
    ]:
        sub = agg_df[agg_df["eval_split"] == split_name].sort_values("n_demos")
        if sub.empty:
            continue
        x = sub["n_demos"].to_numpy(float)
        y = sub["success_mean"].to_numpy(float) * 100.0
        lo = sub["boot_ci_low"].to_numpy(float) * 100.0
        hi = sub["boot_ci_high"].to_numpy(float) * 100.0
        ax.plot(x, y, linestyle=style, marker="o", linewidth=2.0, color=color, label=label)
        if split_name == target_split:
            ax.fill_between(
                x, lo, hi, color=color, alpha=0.18, label=f"{split_name} 95% map-boot CI"
            )

    # Reference baseline lines (macro-average across difficulties)
    if baselines_csv is not None and baselines_csv.exists():
        bdf = pd.read_csv(baselines_csv)
        macro = bdf.groupby("agent")["success_rate_mean"].mean()
        line_specs = [
            ("astar", "#16a34a", "-.", "A* oracle (space-time)"),
            ("rule", "#f59e0b", "--", "Rule agent"),
            ("static_astar", "#a855f7", ":", "Static A*"),
            ("random", "#dc2626", ":", "Random"),
        ]
        for agent_name, color, ls, lbl in line_specs:
            if agent_name in macro.index:
                val = float(macro[agent_name]) * 100.0
                ax.axhline(
                    val, color=color, linestyle=ls, linewidth=1.3, label=f"{lbl} ({val:.1f}%)"
                )

    if ppo_csv is not None and ppo_csv.exists():
        pdf = pd.read_csv(ppo_csv)
        if "success_rate_mean" in pdf.columns and not pdf.empty:
            val = float(pdf["success_rate_mean"].mean()) * 100.0
            ax.axhline(
                val,
                color="#0f172a",
                linestyle="-.",
                linewidth=1.4,
                label=f"PPO scratch ({val:.1f}%)",
            )

    ax.set_xscale("log")
    ax.set_xticks(sorted(agg_df["n_demos"].unique().tolist()))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Number of Expert Demonstration Episodes (log scale)")
    ax.set_ylabel("Rollout Success Rate (%)")
    ax.set_ylim(-3, 105)
    ax.set_title("ATLAS E1/E3: Behavior Cloning Success vs Demonstration Count (5 seeds)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, frameon=False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_per_difficulty(diff_df: pd.DataFrame, output_path: Path) -> None:
    if diff_df.empty:
        return
    split_name = "test" if "test" in diff_df["eval_split"].values else "val"
    sub = diff_df[diff_df["eval_split"] == split_name]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    colors = {
        "static_maze": "#2563eb",
        "keys_doors": "#7c3aed",
        "traps": "#ea580c",
        "moving_hazards": "#dc2626",
    }
    for diff, grp in sub.groupby("difficulty"):
        grp = grp.sort_values("n_demos")
        ax.plot(
            grp["n_demos"],
            grp["success_rate_mean"] * 100.0,
            marker="o",
            linewidth=2.0,
            color=colors.get(str(diff), "#334155"),
            label=str(diff),
        )
    ax.set_xscale("log")
    ax.set_xticks(sorted(sub["n_demos"].unique().tolist()))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Number of Expert Demonstration Episodes (log scale)")
    ax.set_ylabel("Rollout Success Rate (%)")
    ax.set_ylim(-3, 105)
    ax.set_title(f"ATLAS E5: Per-Difficulty BC Success ({split_name} split)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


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

        episodes, demo_meta = load_demos(demo_dir)
        verify_demo_leakage(episodes, val_maps, test_maps)
        print(
            f"Loaded {len(episodes)} demos (commit={demo_meta.get('git_commit')}, "
            f"phase={demo_meta.get('include_hazard_phase')})"
        )

        bc_cfg = cfg["bc"]
        counts = [int(c) for c in bc_cfg["demo_counts"]]
        seeds = [int(s) for s in bc_cfg["seeds"]]
        out_dir = Path(cfg["outputs"]["sweep_dir"])
        ckpt_dir = Path(cfg["outputs"]["checkpoints_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        eval_splits: list[tuple[str, list]] = [("train", train_maps[:120]), ("val", val_maps)]
        if not args.skip_test:
            eval_splits.append(("test", test_maps))

        run_rows: list[dict] = []
        ep_chunks: list[pd.DataFrame] = []

        for seed in seeds:
            nested = build_nested_subsets(episodes, counts, seed=seed)
            for k in counts:
                sub_eps = nested[k]
                obs, act = flatten_episodes(sub_eps)
                ckpt_path = ckpt_dir / f"bc_n{k}_seed{seed}.zip"
                print(f"[seed={seed} | n_demos={k:3d} | transitions={len(act):5d}] training BC...")

                res = train_bc(
                    obs=obs,
                    actions=act,
                    env_template_maps=train_maps,
                    val_maps=val_maps,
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
                    fixed_grad_steps=int(bc_cfg.get("fixed_grad_steps", 1200)),
                    eval_every_steps=int(bc_cfg.get("eval_every_steps", 200)),
                    use_class_weights=bool(bc_cfg.get("use_class_weights", True)),
                    device=str(bc_cfg.get("device", "cpu")),
                    save_path=ckpt_path,
                )

                agent_name = f"bc_n{k}"
                for split_name, split_maps in eval_splits:
                    ep_df, _, _ = evaluate_agents(
                        agents={
                            agent_name: lambda _, m=res.model, n=agent_name: make_bc_agent(
                                m, name=n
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
                    ep_chunks.append(ep_df)

                    sr = float(ep_df["success"].mean())
                    run_rows.append(
                        {
                            "n_demos": k,
                            "seed": seed,
                            "eval_split": split_name,
                            "n_transitions": int(len(act)),
                            "n_families": len({ep.family_id for ep in sub_eps}),
                            "train_loss": res.final_train_loss,
                            "train_acc": res.final_train_acc,
                            "best_val_step": res.best_step,
                            "success_rate": sr,
                            "peak_rss_gb": round(res.peak_rss_gb, 3),
                        }
                    )
                # Persist incrementally after every single (seed, k) run so no progress is lost.
                pd.DataFrame(run_rows).to_csv(out_dir / "runs_progress.csv", index=False)

        all_ep_df = pd.concat(ep_chunks, ignore_index=True)
        runs_df = pd.DataFrame(run_rows)
        all_ep_df.to_csv(out_dir / "episodes.csv", index=False)
        runs_df.to_csv(out_dir / "runs.csv", index=False)

        # Aggregate E1/E3 (overall) with map-level bootstrap CIs
        agg_rows = []
        for (split_name, k), grp in all_ep_df.groupby(["eval_split", "n_demos"]):
            sr, lo, hi = _overall_success_and_ci(grp, seed=42 + int(k))
            seed_srs = runs_df[
                (runs_df["eval_split"] == split_name) & (runs_df["n_demos"] == k)
            ]["success_rate"]
            pr_succ = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            agg_rows.append(
                {
                    "eval_split": split_name,
                    "n_demos": int(k),
                    "success_mean": sr,
                    "success_std": float(seed_srs.std(ddof=1)) if len(seed_srs) > 1 else 0.0,
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "path_ratio_succ_mean": float(pr_succ.mean()) if len(pr_succ) > 0 else np.nan,
                    "peak_rss_gb": float(runs_df["peak_rss_gb"].max()),
                }
            )
        agg_df = pd.DataFrame(agg_rows).sort_values(["eval_split", "n_demos"])
        agg_df.to_csv(out_dir / "summary_overall.csv", index=False)

        # Aggregate E5 (per difficulty)
        diff_rows = []
        for (split_name, k, diff), grp in all_ep_df.groupby(
            ["eval_split", "n_demos", "difficulty"]
        ):
            sr, lo, hi = _overall_success_and_ci(grp, seed=100 + int(k))
            pr_succ = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            diff_rows.append(
                {
                    "eval_split": split_name,
                    "n_demos": int(k),
                    "difficulty": diff,
                    "success_rate_mean": sr,
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "path_ratio_succ_mean": float(pr_succ.mean()) if len(pr_succ) > 0 else np.nan,
                }
            )
        diff_df = pd.DataFrame(diff_rows)
        diff_df.to_csv(out_dir / "summary_by_difficulty.csv", index=False)

        baselines_csv = Path(cfg["outputs"]["baselines_summary"])
        ppo_csv = Path(cfg["outputs"]["ppo_scratch_summary"])
        _plot_demo_curve(agg_df, out_dir / "e1_demo_curve.png", baselines_csv, ppo_csv)
        _plot_per_difficulty(diff_df, out_dir / "e5_per_difficulty.png")

        print("\n=== E1/E3 Summary (Overall Success Rate) ===")
        print(agg_df.to_string(index=False))
        print(f"\nSaved plots and CSVs to {out_dir}")
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
