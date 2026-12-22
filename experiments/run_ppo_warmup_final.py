"""5-seed comparison: critic-warmed BC+PPO vs matched PPO-from-scratch (key-aware shaping)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from atlas.env import GridWorldEnv, MapSpec, TaskConfig, load_split
from atlas.rl import build_ppo_model
from atlas.rl.shaping import KeyAwareShapingWrapper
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


def _set_actor_trainable(model: PPO, trainable: bool) -> None:
    policy = model.policy
    for module in (policy.features_extractor, policy.mlp_extractor.policy_net, policy.action_net):
        for p in module.parameters():
            p.requires_grad = trainable
    for module in (policy.mlp_extractor.value_net, policy.value_net):
        for p in module.parameters():
            p.requires_grad = True


def _eval_modes(
    model: PPO,
    val_maps: list[MapSpec],
    *,
    task: TaskConfig,
    seed: int,
    method: str,
    step: int,
) -> pd.DataFrame:
    modes = ("argmax", "sample", "argmax+mask+no_loop")
    agents = {
        md: (lambda s, m=model, mode=md: WrappedPolicyAgent(m, mode=mode, seed=s)) for md in modes
    }
    ep_df, _, _ = evaluate_agents(
        agents=agents,
        maps=val_maps,
        seeds=[seed],
        task=task,
        include_hazard_phase=True,
    )
    ep_df["method"] = method
    ep_df["train_seed"] = seed
    ep_df["timesteps"] = step
    ep_df["inference_mode"] = ep_df["agent"]
    return ep_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="5-seed critic-warmed BC+PPO vs scratch on val.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--warmup-steps", type=int, default=15_000)
    parser.add_argument("--joint-steps", type=int, default=85_000)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/ppo_warmup_v2"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/ppo_warmup_v2"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_runtime(cpu_threads=4)
    stop_guard = start_memory_guard(limit_gb=9.0)

    try:
        train_maps = load_split("data/generated/splits_v2", "train")
        val_maps = load_split("data/generated/splits_v2", "val")
        task = TaskConfig(max_steps=100)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.ckpt_dir.mkdir(parents=True, exist_ok=True)

        total_ts = args.warmup_steps + args.joint_steps
        ep_chunks: list[pd.DataFrame] = []
        run_rows: list[dict] = []

        for seed in args.seeds:
            bc_path = Path(f"checkpoints/imitation_v2/bc_v2_n1500_seed{seed}.zip")

            for method in ("warmstart_keyaware", "scratch_keyaware"):
                set_global_seed(seed)
                env = KeyAwareShapingWrapper(
                    GridWorldEnv(maps=train_maps, task=task, include_hazard_phase=True),
                    coef=0.05,
                )

                if method == "warmstart_keyaware":
                    model = PPO.load(
                        str(bc_path),
                        env=env,
                        device="cpu",
                        learning_rate=3e-5,
                        n_steps=512,
                        batch_size=64,
                        n_epochs=5,
                        gamma=0.99,
                        gae_lambda=0.95,
                        ent_coef=0.0005,
                        seed=seed,
                    )
                    model.clip_range = lambda _: 0.1
                else:
                    model = build_ppo_model(
                        env,
                        arch="agent_vin",
                        channels=32,
                        n_layers=6,
                        features_dim=64,
                        hidden_dim=64,
                        learning_rate=3e-4,
                        n_steps=512,
                        batch_size=64,
                        n_epochs=5,
                        gamma=0.99,
                        gae_lambda=0.95,
                        ent_coef=0.005,
                        seed=seed,
                        device="cpu",
                    )

                print(f"\n[{method} | seed={seed}] total={total_ts} steps")
                with PeakMemoryTracker() as mem:
                    ep0 = _eval_modes(model, val_maps, task=task, seed=seed, method=method, step=0)
                    ep_chunks.append(ep0)
                    for md in ("argmax", "sample", "argmax+mask+no_loop"):
                        run_rows.append(
                            {
                                "method": method,
                                "seed": seed,
                                "timesteps": 0,
                                "inference_mode": md,
                                "val_success": float(
                                    ep0.loc[ep0["inference_mode"] == md, "success"].mean()
                                ),
                                "peak_rss_gb": round(mem.peak_gb, 3),
                            }
                        )
                    print(
                        f"  step=     0 | argmax="
                        f"{ep0.loc[ep0['inference_mode']=='argmax','success'].mean()*100:5.1f}% | "
                        f"sample={ep0.loc[ep0['inference_mode']=='sample','success'].mean()*100:5.1f}%"
                    )

                    if method == "warmstart_keyaware":
                        # Phase 1: critic-only warmup (actor + CNN frozen bit-for-bit)
                        snap = model.policy.action_net.weight.detach().clone()
                        _set_actor_trainable(model, False)
                        model.policy.optimizer = torch.optim.Adam(
                            [p for p in model.policy.parameters() if p.requires_grad],
                            lr=1e-3,
                        )
                        model.learn(total_timesteps=args.warmup_steps, reset_num_timesteps=False)
                        assert torch.equal(snap, model.policy.action_net.weight.detach())

                        _set_actor_trainable(model, True)
                        model.learning_rate = 3e-5
                        model.lr_schedule = lambda _: 3e-5
                        model.ent_coef = 0.0005
                        model.clip_range = lambda _: 0.1
                        model.policy.optimizer = torch.optim.Adam(
                            model.policy.parameters(), lr=3e-5
                        )
                        cur = args.warmup_steps
                        remaining = args.joint_steps
                    else:
                        cur = 0
                        remaining = total_ts

                    # Eval checkpoints at ~25k increments ending at total_ts
                    first_target = (
                        args.warmup_steps + args.eval_every
                        if method == "warmstart_keyaware"
                        else args.eval_every
                    )
                    next_target = min(total_ts, first_target)
                    while remaining > 0:
                        chunk = min(remaining, max(1, next_target - cur))
                        model.learn(total_timesteps=chunk, reset_num_timesteps=False)
                        cur += chunk
                        remaining -= chunk
                        next_target = min(total_ts, cur + args.eval_every)
                        ep_c = _eval_modes(
                            model, val_maps, task=task, seed=seed, method=method, step=cur
                        )
                        ep_chunks.append(ep_c)
                        for md in ("argmax", "sample", "argmax+mask+no_loop"):
                            run_rows.append(
                                {
                                    "method": method,
                                    "seed": seed,
                                    "timesteps": cur,
                                    "inference_mode": md,
                                    "val_success": float(
                                        ep_c.loc[ep_c["inference_mode"] == md, "success"].mean()
                                    ),
                                    "peak_rss_gb": round(mem.peak_gb, 3),
                                }
                            )
                        raw_sr = float(
                            ep_c.loc[ep_c["inference_mode"] == "argmax", "success"].mean()
                        )
                        smp_sr = float(
                            ep_c.loc[ep_c["inference_mode"] == "sample", "success"].mean()
                        )
                        wrp_sr = float(
                            ep_c.loc[
                                ep_c["inference_mode"] == "argmax+mask+no_loop", "success"
                            ].mean()
                        )
                        print(
                            f"  step={cur:6d} | argmax={raw_sr*100:5.1f}% | "
                            f"sample={smp_sr*100:5.1f}% | wrapped={wrp_sr*100:5.1f}% | "
                            f"rss={mem.peak_gb:.2f}GB"
                        )

                model.save(str(args.ckpt_dir / f"{method}_seed{seed}.zip"))
                pd.DataFrame(run_rows).to_csv(args.output_dir / "runs_progress.csv", index=False)
                del model, env
                cleanup_memory()

        full_ep = pd.concat(ep_chunks, ignore_index=True)
        runs_df = pd.DataFrame(run_rows)
        full_ep.to_csv(args.output_dir / "episodes.csv", index=False)
        runs_df.to_csv(args.output_dir / "runs.csv", index=False)

        final_ep = full_ep[full_ep["timesteps"] == total_ts]
        init_ep = full_ep[
            (full_ep["method"] == "warmstart_keyaware") & (full_ep["timesteps"] == 0)
        ]

        paired_rows = []
        for md in ("argmax", "sample", "argmax+mask+no_loop"):
            ws_f = final_ep[
                (final_ep["method"] == "warmstart_keyaware") & (final_ep["inference_mode"] == md)
            ]
            sc_f = final_ep[
                (final_ep["method"] == "scratch_keyaware") & (final_ep["inference_mode"] == md)
            ]
            bc_0 = init_ep[init_ep["inference_mode"] == md]
            ws_lo, ws_hi = map_level_bootstrap_ci(ws_f, "success", seed=42)
            d_sc, lo_sc, hi_sc = paired_map_bootstrap_diff_ci(ws_f, sc_f, "success", seed=42)
            d_bc, lo_bc, hi_bc = paired_map_bootstrap_diff_ci(ws_f, bc_0, "success", seed=43)
            pr_ws = ws_f.loc[ws_f["success"] == 1, "path_ratio"].dropna()
            paired_rows.append(
                {
                    "inference_mode": md,
                    "bc_init": float(bc_0["success"].mean()),
                    "ws_final": float(ws_f["success"].mean()),
                    "ws_boot_ci_low": ws_lo,
                    "ws_boot_ci_high": ws_hi,
                    "scratch_final": float(sc_f["success"].mean()),
                    "ws_minus_scratch": d_sc,
                    "ws_minus_scratch_ci_low": lo_sc,
                    "ws_minus_scratch_ci_high": hi_sc,
                    "ws_minus_bc": d_bc,
                    "ws_minus_bc_ci_low": lo_bc,
                    "ws_minus_bc_ci_high": hi_bc,
                    "ws_path_ratio_succ": float(pr_ws.mean()) if len(pr_ws) > 0 else np.nan,
                }
            )
        paired_df = pd.DataFrame(paired_rows)
        paired_df.to_csv(args.output_dir / "paired_final_comparison.csv", index=False)

        # Plot curves
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
        for ax, (md, title) in zip(
            axes,
            [("argmax", "Raw Policy (argmax)"), ("sample", "Sampled Policy (sample)")],
            strict=True,
        ):
            naive_csv = Path("reports/ppo_compare_v2/learning_curves.csv")
            if naive_csv.exists():
                ndf = pd.read_csv(naive_csv)
                ns = ndf[
                    (ndf["method"] == "ppo_warmstart") & (ndf["inference_mode"] == md)
                ].sort_values("timesteps")
                ax.plot(
                    ns["timesteps"] / 1000.0,
                    ns["val_success_mean"] * 100.0,
                    color="#94a3b8",
                    linestyle="--",
                    marker="s",
                    linewidth=1.5,
                    label="Naive BC+PPO (no warmup)",
                )
            for method, col, lbl in [
                ("warmstart_keyaware", "#16a34a", "Warmup+KeyAware BC+PPO"),
                ("scratch_keyaware", "#ea580c", "KeyAware PPO from scratch"),
            ]:
                sub = (
                    full_ep[(full_ep["method"] == method) & (full_ep["inference_mode"] == md)]
                    .groupby("timesteps", as_index=False)["success"]
                    .mean()
                    .sort_values("timesteps")
                )
                ax.plot(
                    sub["timesteps"] / 1000.0,
                    sub["success"] * 100.0,
                    color=col,
                    marker="o",
                    linewidth=2.2,
                    label=lbl,
                )
            ax.set_xlabel("PPO Timesteps (thousands)")
            ax.set_title(title)
            ax.set_ylim(-3, 105)
            ax.grid(True, linestyle=":", alpha=0.5)
        axes[0].set_ylabel("Unseen Val Success (%)")
        axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, frameon=False)
        fig.suptitle(
            "ATLAS Stage 4b: Critic-Warmed Key-Aware BC+PPO vs Scratch (5 seeds, val)",
            fontsize=11.5,
        )
        fig.tight_layout()
        fig.savefig(args.output_dir / "warmup_keyaware_curves.png", dpi=160)
        plt.close(fig)

        print("\n=== Stage 4b Final Paired Comparison (val, 5 seeds, 100k steps) ===")
        print(paired_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
