"""Task 3: 5-row ablation separating lr, critic warmup, and key-aware shaping (5 seeds, val)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from atlas.env import GridWorldEnv, MapSpec, TaskConfig, load_split
from atlas.rl.shaping import DistanceShapingWrapper, KeyAwareShapingWrapper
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


def _set_actor_trainable(model: PPO, trainable: bool) -> None:
    policy = model.policy
    for module in (policy.features_extractor, policy.mlp_extractor.policy_net, policy.action_net):
        for p in module.parameters():
            p.requires_grad = trainable
    for module in (policy.mlp_extractor.value_net, policy.value_net):
        for p in module.parameters():
            p.requires_grad = True


def _eval_row(
    model: PPO, val_maps: list[MapSpec], task: TaskConfig, seed: int, row_name: str
) -> pd.DataFrame:
    agents = {
        md: (lambda s, m=model, mode=md: WrappedPolicyAgent(m, mode=mode, seed=s)) for md in MODES
    }
    ep_df, _, _ = evaluate_agents(
        agents=agents, maps=val_maps, seeds=[seed], task=task, include_hazard_phase=True
    )
    ep_df["row"] = row_name
    ep_df["train_seed"] = seed
    ep_df["inference_mode"] = ep_df["agent"]
    return ep_df


def _run_ablation_row(
    *,
    row_name: str,
    lr: float,
    use_warmup: bool,
    use_keyaware: bool,
    seeds: list[int],
    train_maps: list[MapSpec],
    val_maps: list[MapSpec],
    task: TaskConfig,
    ckpt_dir: Path,
    warmup_steps: int = 15_000,
    total_steps: int = 100_000,
    ent_coef: float = 0.0005,
    n_epochs: int = 5,
    clip_val: float = 0.1,
) -> tuple[pd.DataFrame, list[dict]]:
    ep_chunks: list[pd.DataFrame] = []
    run_rows: list[dict] = []
    for seed in seeds:
        set_global_seed(seed)
        bc_path = Path(f"checkpoints/imitation_v2/bc_v2_n1500_seed{seed}.zip")
        base_env = GridWorldEnv(maps=train_maps, task=task, include_hazard_phase=True)
        env = (
            KeyAwareShapingWrapper(base_env, coef=0.05)
            if use_keyaware
            else DistanceShapingWrapper(base_env, coef=0.1)
        )
        model = PPO.load(
            str(bc_path),
            env=env,
            device="cpu",
            learning_rate=lr,
            n_steps=512,
            batch_size=64,
            n_epochs=n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=ent_coef,
            seed=seed,
        )
        model.clip_range = lambda _, cv=clip_val: cv

        with PeakMemoryTracker() as mem:
            if use_warmup:
                snap_action = model.policy.action_net.weight.detach().clone()
                snap_trunk = model.policy.features_extractor.stem[0].weight.detach().clone()
                _set_actor_trainable(model, False)
                model.policy.optimizer = torch.optim.Adam(
                    [p for p in model.policy.parameters() if p.requires_grad],
                    lr=1e-3,
                )
                model.learn(total_timesteps=warmup_steps, reset_num_timesteps=False)
                assert torch.equal(
                    snap_action, model.policy.action_net.weight.detach()
                ), f"Row {row_name} seed {seed}: action_net changed during warmup!"
                assert torch.equal(
                    snap_trunk, model.policy.features_extractor.stem[0].weight.detach()
                ), f"Row {row_name} seed {seed}: CNN trunk changed during warmup!"

                _set_actor_trainable(model, True)
                model.learning_rate = lr
                model.lr_schedule = lambda _, _lr=lr: _lr
                model.ent_coef = ent_coef
                model.clip_range = lambda _, cv=clip_val: cv
                model.policy.optimizer = torch.optim.Adam(model.policy.parameters(), lr=lr)
                model.learn(total_timesteps=total_steps - warmup_steps, reset_num_timesteps=False)
            else:
                model.learn(total_timesteps=total_steps, reset_num_timesteps=False)

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(ckpt_dir / f"{row_name}_seed{seed}.zip"))

        ep_df = _eval_row(model, val_maps, task, seed, row_name)
        ep_df["peak_rss_gb"] = round(mem.peak_gb, 3)
        ep_chunks.append(ep_df)
        for md in MODES:
            sr = float(ep_df.loc[ep_df["inference_mode"] == md, "success"].mean())
            run_rows.append(
                {
                    "row": row_name,
                    "seed": seed,
                    "inference_mode": md,
                    "val_success": sr,
                    "peak_rss_gb": round(mem.peak_gb, 3),
                }
            )
        print(
            f"[{row_name} | seed={seed}] "
            + " | ".join(
                f"{md}={ep_df.loc[ep_df['inference_mode']==md,'success'].mean()*100:.1f}%"
                for md in MODES
            )
            + f" | rss={mem.peak_gb:.2f}GB",
            flush=True,
        )
        del model, env
        cleanup_memory()
    return pd.concat(ep_chunks, ignore_index=True), run_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 3: 5-row warm-start PPO ablation.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--output-dir", type=Path, default=Path("reports/task3_warmup_ablation"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/task3_warmup_ablation"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_runtime(cpu_threads=4)
    stop_guard = start_memory_guard(limit_gb=9.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        train_maps = load_split("data/generated/splits_v2", "train")
        val_maps = load_split("data/generated/splits_v2", "val")
        task = TaskConfig(max_steps=100)

        # Load BC init (step 0) and Row A (Stage 4) and Row E (Stage 4b) from saved eval CSVs
        s4_ep = pd.read_csv("reports/ppo_compare_v2/episodes.csv")
        bc_df = s4_ep[(s4_ep["method"] == "ppo_warmstart") & (s4_ep["timesteps"] == 0)].copy()
        bc_df["row"] = "BC_init"

        row_a = s4_ep[(s4_ep["method"] == "ppo_warmstart") & (s4_ep["timesteps"] == 100000)].copy()
        row_a["row"] = "A_lr3e4_nowarm_dist"

        s4b_ep = pd.read_csv("reports/ppo_warmup_v2/episodes.csv")
        row_e = s4b_ep[
            (s4b_ep["method"] == "warmstart_keyaware") & (s4b_ep["timesteps"] == 100000)
        ].copy()
        row_e["row"] = "E_lr3e5_warm_keyaware"

        all_ep_parts = [bc_df, row_a]
        all_run_rows: list[dict] = []

        # Run B, C, D fresh with identical n_epochs=5, ent_coef=0.0005, clip=0.1 (matches E)
        specs = [
            ("B_lr3e5_nowarm_dist", 3e-5, False, False),
            ("C_lr3e4_warm_dist", 3e-4, True, False),
            ("D_lr3e5_warm_dist", 3e-5, True, False),
        ]
        for rname, lr, warm, ka in specs:
            r_ep, r_rows = _run_ablation_row(
                row_name=rname,
                lr=lr,
                use_warmup=warm,
                use_keyaware=ka,
                seeds=args.seeds,
                train_maps=train_maps,
                val_maps=val_maps,
                task=task,
                ckpt_dir=args.ckpt_dir,
            )
            all_ep_parts.append(r_ep)
            all_run_rows.extend(r_rows)
            pd.DataFrame(all_run_rows).to_csv(args.output_dir / "runs_progress.csv", index=False)

        all_ep_parts.append(row_e)
        full_ep = pd.concat(all_ep_parts, ignore_index=True)
        full_ep.to_csv(args.output_dir / "episodes.csv", index=False)

        row_order = [
            "A_lr3e4_nowarm_dist",
            "B_lr3e5_nowarm_dist",
            "C_lr3e4_warm_dist",
            "D_lr3e5_warm_dist",
            "E_lr3e5_warm_keyaware",
        ]
        summary_rows = []
        for md in MODES:
            bc_m = bc_df[bc_df["inference_mode"] == md]
            a_m = row_a[row_a["inference_mode"] == md]
            for rname in row_order:
                rf = full_ep[(full_ep["row"] == rname) & (full_ep["inference_mode"] == md)]
                lo, hi = map_level_bootstrap_ci(rf, "success", seed=42)
                d_bc, bc_lo, bc_hi = paired_map_bootstrap_diff_ci(rf, bc_m, "success", seed=42)
                d_a, a_lo, a_hi = paired_map_bootstrap_diff_ci(rf, a_m, "success", seed=43)
                pr = rf.loc[rf["success"] == 1, "path_ratio"].dropna()
                summary_rows.append(
                    {
                        "inference_mode": md,
                        "row": rname,
                        "val_success": float(rf["success"].mean()),
                        "boot_ci_low": lo,
                        "boot_ci_high": hi,
                        "vs_bc": d_bc,
                        "vs_bc_lo": bc_lo,
                        "vs_bc_hi": bc_hi,
                        "vs_bc_excl0": bool(bc_lo > 0.0 or bc_hi < 0.0),
                        "vs_rowA": d_a,
                        "vs_rowA_lo": a_lo,
                        "vs_rowA_hi": a_hi,
                        "vs_rowA_excl0": bool(a_lo > 0.0 or a_hi < 0.0),
                        "path_ratio_succ": float(pr.mean()) if len(pr) > 0 else np.nan,
                    }
                )
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(args.output_dir / "ablation_summary.csv", index=False)

        write_provenance(
            args.output_dir,
            config_path="cli:run_task3_warmup_ablation.py",
            seeds=args.seeds,
            extra={
                "note_row_A": (
                    "Row A reused from reports/ppo_compare_v2 (n_epochs=10, ent_coef=0.01, "
                    "clip=0.2); Rows B-E share n_epochs=5, ent_coef=0.0005, clip=0.1."
                ),
                "actor_trunk_frozen_verified_torch_equal": True,
                "peak_rss_gb": float(pd.DataFrame(all_run_rows)["peak_rss_gb"].max()),
            },
        )
        print("\n=== TASK 3: 5-ROW WARM-START PPO ABLATION (VAL, 5 SEEDS, 100k STEPS) ===")
        print(summary_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
