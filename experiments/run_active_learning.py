"""Module 6b: Active learning comparison across 4 strategies and 5 seeds on val.

Strategies: random, uncertainty (ensemble MI), diversity (k-center), hybrid.
Pool: splits_v2/train (disjoint from val and locked final test split).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atlas.active import (
    extract_map_features,
    score_maps_uncertainty,
    select_batch,
)
from atlas.env import GridWorldEnv, MapSpec, TaskConfig, load_split
from atlas.imitation import DemoEpisode, flatten_episodes, load_demos, train_bc
from atlas.uncertainty import PolicyEnsemble
from atlas.utils import (
    PeakMemoryTracker,
    cleanup_memory,
    configure_runtime,
    start_memory_guard,
)
from atlas.utils.eval import map_level_bootstrap_ci

STRATEGIES: tuple[str, ...] = ("random", "uncertainty", "diversity", "hybrid")


def _initial_stratified_indices(episodes: list[DemoEpisode], init_n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    by_diff: dict[str, list[int]] = defaultdict(list)
    for i, ep in enumerate(episodes):
        by_diff[ep.difficulty].append(i)
    diffs = sorted(by_diff)
    for d in diffs:
        rng.shuffle(by_diff[d])
    chosen: list[int] = []
    pos = 0
    while len(chosen) < init_n:
        for d in diffs:
            if pos < len(by_diff[d]) and len(chosen) < init_n:
                chosen.append(by_diff[d][pos])
        pos += 1
    return chosen


def _eval_ensemble_val(
    ensemble: PolicyEnsemble,
    val_maps: list[MapSpec],
    task: TaskConfig,
) -> tuple[float, list[int]]:
    env = GridWorldEnv(maps=val_maps, task=task, include_hazard_phase=True)
    outcomes: list[int] = []
    for idx, spec in enumerate(val_maps):
        obs, _ = env.reset(seed=spec.seed, options={"map_index": idx})
        done = False
        info = {}
        while not done:
            est = ensemble.estimate(obs)
            obs, _, term, trunc, info = env.step(est.action)
            done = term or trunc
        outcomes.append(int(info["success"]))
    return float(np.mean(outcomes)), outcomes


def _train_ensemble(
    selected_eps: list[DemoEpisode],
    train_maps: list[MapSpec],
    *,
    n_members: int,
    base_seed: int,
    task: TaskConfig,
    grad_steps: int,
    train_batch_size: int = 128,
) -> PolicyEnsemble:
    obs, act = flatten_episodes(selected_eps)
    models = []
    for m in range(n_members):
        res = train_bc(
            obs=obs,
            actions=act,
            env_template_maps=train_maps,
            val_maps=(),
            task=task,
            include_hazard_phase=True,
            seed=base_seed * 10 + m,
            arch="agent_vin",
            channels=32,
            n_layers=6,
            features_dim=64,
            lr=1e-3,
            weight_decay=1e-5,
            batch_size=train_batch_size,
            fixed_grad_steps=grad_steps,
            eval_every_steps=grad_steps,
            use_class_weights=True,
            device="cpu",
        )
        models.append(res.model)
    return PolicyEnsemble(models, name=f"al_ens_{n_members}")


def _demos_to_target(agg_df: pd.DataFrame, target: float) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for st in STRATEGIES:
        sub = agg_df[agg_df["strategy"] == st].sort_values("n_demos")
        hit = sub[sub["val_success_mean"] >= target]
        out[st] = float(hit["n_demos"].iloc[0]) if not hit.empty else None
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Module 6b active learning benchmark.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--init-demos", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--members", type=int, default=3)
    parser.add_argument("--grad-steps", type=int, default=200)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--score-subsample", type=int, default=180)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/active_learning_v2"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_runtime(cpu_threads=4)
    stop_guard = start_memory_guard(limit_gb=9.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        train_maps = load_split("data/generated/splits_v2", "train")
        val_maps = load_split("data/generated/splits_v2", "val")
        all_demos, _ = load_demos("data/generated/demos_astar_v2")
        map_by_id = {m.map_id: m for m in train_maps}
        pool_maps = [map_by_id[ep.map_id] for ep in all_demos]
        features = extract_map_features(pool_maps)
        task = TaskConfig(max_steps=100)

        run_rows: list[dict] = []
        ep_rows: list[dict] = []

        with PeakMemoryTracker() as mem:
            for seed in args.seeds:
                seed_runs_path = args.output_dir / f"seed_{seed}_runs.csv"
                seed_eps_path = args.output_dir / f"seed_{seed}_episodes.csv"
                if seed_runs_path.exists() and seed_eps_path.exists():
                    print(f"[AL | seed={seed}] loaded cached {seed_runs_path}", flush=True)
                    run_rows.extend(pd.read_csv(seed_runs_path).to_dict(orient="records"))
                    ep_rows.extend(pd.read_csv(seed_eps_path).to_dict(orient="records"))
                    continue

                seed_run_rows: list[dict] = []
                seed_ep_rows: list[dict] = []
                init_idx = _initial_stratified_indices(all_demos, args.init_demos, seed=seed)
                for strategy in STRATEGIES:
                    rng = np.random.default_rng(seed * 1000 + STRATEGIES.index(strategy))
                    labeled = list(init_idx)
                    unlabeled = [i for i in range(len(all_demos)) if i not in set(labeled)]

                    print(f"\n[AL | {strategy:11s} | seed={seed}] init={len(labeled)}", flush=True)
                    for r in range(args.rounds + 1):
                        sel_eps = [all_demos[i] for i in labeled]
                        ens = _train_ensemble(
                            sel_eps,
                            train_maps,
                            n_members=args.members,
                            base_seed=seed * 100 + r,
                            task=task,
                            grad_steps=args.grad_steps,
                            train_batch_size=args.train_batch_size,
                        )
                        sr, outcomes = _eval_ensemble_val(ens, val_maps, task)
                        n_fams = len({ep.family_id for ep in sel_eps})
                        print(
                            f"  round={r} | n_demos={len(labeled):3d} | fams={n_fams:3d} | "
                            f"val_sr={sr*100:5.1f}% | rss={mem.peak_gb:.2f}GB",
                            flush=True,
                        )
                        row = {
                            "strategy": strategy,
                            "seed": seed,
                            "round": r,
                            "n_demos": len(labeled),
                            "n_families": n_fams,
                            "val_success": sr,
                            "peak_rss_gb": round(mem.peak_gb, 3),
                        }
                        seed_run_rows.append(row)
                        for m_idx, spec in enumerate(val_maps):
                            seed_ep_rows.append(
                                {
                                    "strategy": strategy,
                                    "seed": seed,
                                    "n_demos": len(labeled),
                                    "map_id": spec.map_id,
                                    "difficulty": spec.difficulty.value,
                                    "success": outcomes[m_idx],
                                }
                            )
                        pd.DataFrame(run_rows + seed_run_rows).to_csv(
                            args.output_dir / "runs_progress.csv", index=False
                        )

                        if r < args.rounds and unlabeled:
                            if strategy in ("uncertainty", "hybrid"):
                                sub_n = min(len(unlabeled), args.score_subsample)
                                cand = [
                                    int(x) for x in rng.choice(unlabeled, size=sub_n, replace=False)
                                ]
                                cand_maps = [pool_maps[i] for i in cand]
                                u_scores = score_maps_uncertainty(
                                    ens, cand_maps, task=task, rollout_steps=12
                                )
                            else:
                                cand = unlabeled
                                u_scores = None

                            picked = select_batch(
                                strategy=strategy,
                                pool_indices=cand,
                                labeled_indices=labeled,
                                batch_size=args.batch_size,
                                features=features,
                                uncertainty_scores=u_scores,
                                rng=rng,
                            )
                            picked_set = set(picked)
                            labeled.extend(picked)
                            unlabeled = [i for i in unlabeled if i not in picked_set]

                        del ens
                        cleanup_memory()

                pd.DataFrame(seed_run_rows).to_csv(seed_runs_path, index=False)
                pd.DataFrame(seed_ep_rows).to_csv(seed_eps_path, index=False)
                run_rows.extend(seed_run_rows)
                ep_rows.extend(seed_ep_rows)

        runs_df = pd.DataFrame(run_rows)
        ep_df = pd.DataFrame(ep_rows)
        runs_df.to_csv(args.output_dir / "runs.csv", index=False)
        ep_df.to_csv(args.output_dir / "episodes.csv", index=False)

        agg_rows = []
        for (st, n_d), grp in ep_df.groupby(["strategy", "n_demos"]):
            rgrp = runs_df[(runs_df["strategy"] == st) & (runs_df["n_demos"] == n_d)]
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42 + int(n_d))
            agg_rows.append(
                {
                    "strategy": st,
                    "n_demos": int(n_d),
                    "avg_families": float(rgrp["n_families"].mean()),
                    "val_success_mean": float(grp["success"].mean()),
                    "val_success_std": (
                        float(rgrp["val_success"].std(ddof=1)) if len(rgrp) > 1 else 0.0
                    ),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "peak_rss_gb": round(mem.peak_gb, 3),
                }
            )
        agg_df = pd.DataFrame(agg_rows).sort_values(["strategy", "n_demos"])
        agg_df.to_csv(args.output_dir / "summary.csv", index=False)

        # Plot acquisition curves
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        colors = {
            "random": "#64748b",
            "uncertainty": "#dc2626",
            "diversity": "#0284c7",
            "hybrid": "#16a34a",
        }
        for st in STRATEGIES:
            sub = agg_df[agg_df["strategy"] == st].sort_values("n_demos")
            x = sub["n_demos"].to_numpy(float)
            y = sub["val_success_mean"].to_numpy(float) * 100.0
            sd = sub["val_success_std"].to_numpy(float) * 100.0
            ax.plot(x, y, marker="o", linewidth=2.2, color=colors[st], label=st)
            ax.fill_between(x, y - sd, y + sd, color=colors[st], alpha=0.14)

        ax.set_xlabel("Demonstrations Consumed (Episodes)")
        ax.set_ylabel("Ensemble Rollout Success on Unseen Val (%)")
        ax.set_ylim(0, 85)
        ax.set_title(
            f"ATLAS Module 6b: Active Learning ({len(args.seeds)} seeds, "
            f"{args.members}-member ensemble)"
        )
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(args.output_dir / "active_learning_curves.png", dpi=160)
        plt.close(fig)

        print("\n=== Active Learning Summary (val, 5 seeds) ===")
        print(agg_df.to_string(index=False))
        print("\nDemos needed to reach 40%:", _demos_to_target(agg_df, 0.40))
        print("Demos needed to reach 50%:", _demos_to_target(agg_df, 0.50))
        print(f"Peak RSS memory: {mem.peak_gb:.3f} GB")
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
