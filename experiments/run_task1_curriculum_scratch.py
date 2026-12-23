"""Task 1: Curriculum scratch PPO baseline (5 seeds, 160k steps, evaluated on unseen val)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from atlas.env import Difficulty, GridWorldEnv, TaskConfig, load_split
from atlas.rl import build_ppo_model
from atlas.rl.shaping import DistanceShapingWrapper
from atlas.rl.wrappers import WrappedPolicyAgent
from atlas.utils import (
    PeakMemoryTracker,
    cleanup_memory,
    configure_runtime,
    set_global_seed,
    start_memory_guard,
)
from atlas.utils.eval import (
    evaluate_agents,
    map_level_bootstrap_ci,
    paired_map_bootstrap_diff_ci,
)
from atlas.utils.provenance import write_provenance

MODES = ("argmax", "sample", "argmax+mask+no_loop")


def _balanced_stage_maps(train_maps: list, diffs: tuple[Difficulty, ...], total_per_stage: int):
    """Draw balanced maps across `diffs` from the FULL train split (no difficulty-slice bug)."""
    out = []
    for d in diffs:
        d_maps = [m for m in train_maps if m.difficulty == d]
        out.extend(d_maps)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 1: Curriculum scratch PPO (5 seeds, val).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--stage-steps", type=int, default=40_000)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/task1_curriculum_scratch"))
    parser.add_argument(
        "--ckpt-dir", type=Path, default=Path("checkpoints/task1_curriculum_scratch")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_runtime(cpu_threads=4)
    stop_guard = start_memory_guard(limit_gb=9.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        train_maps = load_split("data/generated/splits_v2", "train")
        val_maps = load_split("data/generated/splits_v2", "val")
        task = TaskConfig(max_steps=100)

        stage_defs = [
            ("static_maze", (Difficulty.STATIC_MAZE,)),
            ("static+traps", (Difficulty.STATIC_MAZE, Difficulty.TRAPS)),
            (
                "static+traps+keys_doors",
                (Difficulty.STATIC_MAZE, Difficulty.TRAPS, Difficulty.KEYS_DOORS),
            ),
            (
                "all_balanced",
                (
                    Difficulty.STATIC_MAZE,
                    Difficulty.TRAPS,
                    Difficulty.KEYS_DOORS,
                    Difficulty.MOVING_HAZARDS,
                ),
            ),
        ]

        ep_chunks: list[pd.DataFrame] = []
        bc_chunks: list[pd.DataFrame] = []
        run_rows: list[dict] = []

        for seed in args.seeds:
            set_global_seed(seed)
            ckpt_path = args.ckpt_dir / f"curriculum_scratch_seed{seed}.zip"
            cs_cache = args.output_dir / f"seed_{seed}_cs.csv"
            bc_cache = args.output_dir / f"seed_{seed}_bc.csv"
            if cs_cache.exists() and bc_cache.exists() and ckpt_path.exists():
                print(f"[seed={seed}] loaded cached Task 1 results", flush=True)
                ep_df = pd.read_csv(cs_cache)
                bc_ep = pd.read_csv(bc_cache)
                ep_chunks.append(ep_df)
                bc_chunks.append(bc_ep)
                for md in MODES:
                    run_rows.append(
                        {
                            "method": "curriculum_scratch",
                            "seed": seed,
                            "inference_mode": md,
                            "val_success": float(
                                ep_df.loc[ep_df["inference_mode"] == md, "success"].mean()
                            ),
                            "peak_rss_gb": float(ep_df["peak_rss_gb"].max()),
                        }
                    )
                continue

            with PeakMemoryTracker() as mem:
                model = None
                cur_step = 0
                for stage_name, diffs in stage_defs:
                    s_maps = _balanced_stage_maps(
                        train_maps, diffs, total_per_stage=len(train_maps)
                    )
                    env_s = DistanceShapingWrapper(
                        GridWorldEnv(maps=s_maps, task=task, include_hazard_phase=True),
                        coef=0.1,
                    )
                    if model is None:
                        model = build_ppo_model(
                            env_s,
                            arch="agent_vin",
                            channels=32,
                            n_layers=6,
                            features_dim=64,
                            hidden_dim=64,
                            seed=seed,
                            n_steps=512,
                            batch_size=64,
                            n_epochs=10,
                            learning_rate=3e-4,
                            ent_coef=0.01,
                            device="cpu",
                        )
                    else:
                        model.set_env(env_s)
                    model.learn(total_timesteps=args.stage_steps, reset_num_timesteps=False)
                    cur_step += args.stage_steps
                    print(
                        f"[seed={seed} | {stage_name:23s} | step={cur_step:6d}] "
                        f"n_stage_maps={len(s_maps):4d} rss={mem.peak_gb:.2f}GB",
                        flush=True,
                    )

                assert model is not None
                model.save(str(ckpt_path))

                # Evaluate curriculum scratch PPO on UNSEEN VAL under all 3 modes
                agents = {
                    md: (lambda s, m=model, mode=md: WrappedPolicyAgent(m, mode=mode, seed=s))
                    for md in MODES
                }
                ep_df, _, _ = evaluate_agents(
                    agents=agents,
                    maps=val_maps,
                    seeds=[seed],
                    task=task,
                    include_hazard_phase=True,
                )
                ep_df["method"] = "curriculum_scratch"
                ep_df["train_seed"] = seed
                ep_df["inference_mode"] = ep_df["agent"]
                ep_df["peak_rss_gb"] = round(mem.peak_gb, 3)
                ep_chunks.append(ep_df)

                for md in MODES:
                    sr = float(ep_df.loc[ep_df["inference_mode"] == md, "success"].mean())
                    run_rows.append(
                        {
                            "method": "curriculum_scratch",
                            "seed": seed,
                            "inference_mode": md,
                            "val_success": sr,
                            "peak_rss_gb": round(mem.peak_gb, 3),
                        }
                    )
                print(
                    f"  VAL (seed={seed}): "
                    + " | ".join(
                        f"{md}={ep_df.loc[ep_df['inference_mode']==md,'success'].mean()*100:.1f}%"
                        for md in MODES
                    ),
                    flush=True,
                )
                del model
                cleanup_memory()

            # Load matched bc_n1500_seed{seed}.zip for paired comparison under the SAME wrappers
            bc_model = PPO.load(
                f"checkpoints/imitation_v2/bc_v2_n1500_seed{seed}.zip", device="cpu"
            )
            bc_agents = {
                md: (lambda s, m=bc_model, mode=md: WrappedPolicyAgent(m, mode=mode, seed=s))
                for md in MODES
            }
            bc_ep, _, _ = evaluate_agents(
                agents=bc_agents,
                maps=val_maps,
                seeds=[seed],
                task=task,
                include_hazard_phase=True,
            )
            bc_ep["method"] = "bc_n1500"
            bc_ep["train_seed"] = seed
            bc_ep["inference_mode"] = bc_ep["agent"]
            bc_chunks.append(bc_ep)
            ep_df.to_csv(cs_cache, index=False)
            bc_ep.to_csv(bc_cache, index=False)
            del bc_model
            cleanup_memory()

            pd.DataFrame(run_rows).to_csv(args.output_dir / "runs_progress.csv", index=False)

        cs_all = pd.concat(ep_chunks, ignore_index=True)
        bc_all = pd.concat(bc_chunks, ignore_index=True)
        both = pd.concat([cs_all, bc_all], ignore_index=True)
        both.to_csv(args.output_dir / "episodes.csv", index=False)
        pd.DataFrame(run_rows).to_csv(args.output_dir / "runs.csv", index=False)

        # Overall paired comparison vs bc_n1500 (same wrappers!)
        peak_rss_all = float(cs_all["peak_rss_gb"].max())
        overall_rows = []
        for md in MODES:
            c_df = cs_all[cs_all["inference_mode"] == md]
            b_df = bc_all[bc_all["inference_mode"] == md]
            c_lo, c_hi = map_level_bootstrap_ci(c_df, "success", seed=42)
            b_lo, b_hi = map_level_bootstrap_ci(b_df, "success", seed=42)
            d, d_lo, d_hi = paired_map_bootstrap_diff_ci(c_df, b_df, "success", seed=42)
            c_sd = float(c_df.groupby("train_seed")["success"].mean().std(ddof=1))
            pr = c_df.loc[c_df["success"] == 1, "path_ratio"].dropna()
            overall_rows.append(
                {
                    "inference_mode": md,
                    "curriculum_scratch_mean": float(c_df["success"].mean()),
                    "curriculum_scratch_std": c_sd,
                    "cs_boot_ci_low": c_lo,
                    "cs_boot_ci_high": c_hi,
                    "bc_n1500_mean": float(b_df["success"].mean()),
                    "bc_boot_ci_low": b_lo,
                    "bc_boot_ci_high": b_hi,
                    "cs_minus_bc": d,
                    "diff_ci_low": d_lo,
                    "diff_ci_high": d_hi,
                    "ci_excludes_zero": bool(d_lo > 0.0 or d_hi < 0.0),
                    "cs_timeout_rate": float((c_df["termination_reason"] == "timeout").mean()),
                    "cs_trap_rate": float(c_df["hit_trap"].mean()),
                    "cs_hazard_rate": float(c_df["hit_hazard"].mean()),
                    "cs_path_ratio_succ": float(pr.mean()) if len(pr) > 0 else np.nan,
                    "peak_rss_gb": peak_rss_all,
                }
            )
        overall_df = pd.DataFrame(overall_rows)
        overall_df.to_csv(args.output_dir / "overall_paired.csv", index=False)

        # Per-difficulty paired comparison
        diff_rows = []
        for md in MODES:
            for diff in sorted(cs_all["difficulty"].unique()):
                c_df = cs_all[(cs_all["inference_mode"] == md) & (cs_all["difficulty"] == diff)]
                b_df = bc_all[(bc_all["inference_mode"] == md) & (bc_all["difficulty"] == diff)]
                d, d_lo, d_hi = paired_map_bootstrap_diff_ci(c_df, b_df, "success", seed=42)
                diff_rows.append(
                    {
                        "inference_mode": md,
                        "difficulty": diff,
                        "curriculum_scratch": float(c_df["success"].mean()),
                        "bc_n1500": float(b_df["success"].mean()),
                        "cs_minus_bc": d,
                        "diff_ci_low": d_lo,
                        "diff_ci_high": d_hi,
                        "ci_excludes_zero": bool(d_lo > 0.0 or d_hi < 0.0),
                    }
                )
        diff_df = pd.DataFrame(diff_rows)
        diff_df.to_csv(args.output_dir / "by_difficulty_paired.csv", index=False)

        write_provenance(
            args.output_dir,
            config_path="cli:run_task1_curriculum_scratch.py (shaping_coef=0.1, stage_steps=40000)",
            seeds=args.seeds,
            extra={
                "total_timesteps": args.stage_steps * len(stage_defs),
                "peak_rss_gb": peak_rss_all,
                "stages": [s[0] for s in stage_defs],
            },
        )

        print("\n=== TASK 1 OVERALL (UNSEEN VAL, 5 SEEDS, 160k STEPS) ===")
        print(overall_df.to_string(index=False))
        print("\n=== TASK 1 PER-DIFFICULTY PAIRED VS bc_n1500 ===")
        print(diff_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
