"""Test critic warmup (and optional gentle fine-tuning) for BC-warm-started PPO on val."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from stable_baselines3 import PPO

from atlas.env import GridWorldEnv, MapSpec, TaskConfig, load_split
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


def _run_one(
    *,
    variant_name: str,
    seed: int,
    train_maps: list[MapSpec],
    val_maps: list[MapSpec],
    bc_ckpt: Path,
    task: TaskConfig,
    warmup_steps: int,
    joint_steps: int,
    eval_every: int,
    joint_lr: float,
    joint_ent_coef: float,
    ckpt_dir: Path,
) -> tuple[pd.DataFrame, list[dict]]:
    set_global_seed(seed)
    env = DistanceShapingWrapper(
        GridWorldEnv(maps=train_maps, task=task, include_hazard_phase=True),
        coef=0.1,
    )
    model = PPO.load(
        str(bc_ckpt),
        env=env,
        device="cpu",
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        seed=seed,
    )

    ep_chunks: list[pd.DataFrame] = []
    run_rows: list[dict] = []

    print(
        f"\n[{variant_name} | seed={seed}] warmup={warmup_steps} + joint={joint_steps} "
        f"(joint_lr={joint_lr}, ent={joint_ent_coef})"
    )
    with PeakMemoryTracker() as mem:
        # Step 0 baseline (identical BC checkpoint)
        ep0 = _eval_modes(model, val_maps, task=task, seed=seed, method=variant_name, step=0)
        ep_chunks.append(ep0)
        for md in ("argmax", "sample", "argmax+mask+no_loop"):
            sr = float(ep0.loc[ep0["inference_mode"] == md, "success"].mean())
            run_rows.append(
                {
                    "method": variant_name,
                    "seed": seed,
                    "timesteps": 0,
                    "inference_mode": md,
                    "val_success": sr,
                    "peak_rss_gb": round(mem.peak_gb, 3),
                }
            )
        print(
            f"  step=     0 | argmax="
            f"{ep0.loc[ep0['inference_mode']=='argmax','success'].mean()*100:5.1f}% | "
            f"sample={ep0.loc[ep0['inference_mode']=='sample','success'].mean()*100:5.1f}%"
        )

        # Phase 1: Critic-only warmup (actor + shared CNN trunk frozen!)
        actor_snapshot = model.policy.action_net.weight.detach().clone()
        _set_actor_trainable(model, False)
        model.policy.optimizer = torch.optim.Adam(
            [p for p in model.policy.parameters() if p.requires_grad],
            lr=1e-3,
        )
        model.learn(total_timesteps=warmup_steps, reset_num_timesteps=False)
        assert torch.equal(
            actor_snapshot, model.policy.action_net.weight.detach()
        ), "Actor weights changed during critic warmup!"

        ep_w = _eval_modes(
            model, val_maps, task=task, seed=seed, method=variant_name, step=warmup_steps
        )
        ep_chunks.append(ep_w)
        for md in ("argmax", "sample", "argmax+mask+no_loop"):
            sr = float(ep_w.loc[ep_w["inference_mode"] == md, "success"].mean())
            run_rows.append(
                {
                    "method": variant_name,
                    "seed": seed,
                    "timesteps": warmup_steps,
                    "inference_mode": md,
                    "val_success": sr,
                    "peak_rss_gb": round(mem.peak_gb, 3),
                }
            )
        print(
            f"  step={warmup_steps:6d} (post-warmup, actor frozen) | argmax="
            f"{ep_w.loc[ep_w['inference_mode']=='argmax','success'].mean()*100:5.1f}% | "
            f"sample={ep_w.loc[ep_w['inference_mode']=='sample','success'].mean()*100:5.1f}%"
        )

        # Phase 2: Joint PPO fine-tuning with fresh Adam over all trainable params
        _set_actor_trainable(model, True)
        model.learning_rate = joint_lr
        model.lr_schedule = lambda _, lr=joint_lr: lr
        model.ent_coef = joint_ent_coef
        model.policy.optimizer = torch.optim.Adam(
            [p for p in model.policy.parameters() if p.requires_grad],
            lr=joint_lr,
        )

        cur = warmup_steps
        remaining = joint_steps
        while remaining > 0:
            chunk = min(eval_every, remaining)
            model.learn(total_timesteps=chunk, reset_num_timesteps=False)
            cur += chunk
            remaining -= chunk
            ep_c = _eval_modes(model, val_maps, task=task, seed=seed, method=variant_name, step=cur)
            ep_chunks.append(ep_c)
            for md in ("argmax", "sample", "argmax+mask+no_loop"):
                sr = float(ep_c.loc[ep_c["inference_mode"] == md, "success"].mean())
                run_rows.append(
                    {
                        "method": variant_name,
                        "seed": seed,
                        "timesteps": cur,
                        "inference_mode": md,
                        "val_success": sr,
                        "peak_rss_gb": round(mem.peak_gb, 3),
                    }
                )
            print(
                f"  step={cur:6d} | argmax="
                f"{ep_c.loc[ep_c['inference_mode']=='argmax','success'].mean()*100:5.1f}% | "
                f"sample={ep_c.loc[ep_c['inference_mode']=='sample','success'].mean()*100:5.1f}% | "
                f"wrapped="
                f"{ep_c.loc[ep_c['inference_mode']=='argmax+mask+no_loop','success'].mean()*100:5.1f}%"
                f" | rss={mem.peak_gb:.2f}GB"
            )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(ckpt_dir / f"{variant_name}_seed{seed}.zip"))
    del model, env
    cleanup_memory()
    return pd.concat(ep_chunks, ignore_index=True), run_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Critic-warmup PPO experiments on val.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["warmup_lr3e4", "warmup_gentle"],
        default=["warmup_lr3e4", "warmup_gentle"],
    )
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

        variant_specs = {
            "warmup_lr3e4": (3e-4, 0.01),
            "warmup_gentle": (1e-4, 0.002),
        }

        ep_all: list[pd.DataFrame] = []
        run_all: list[dict] = []

        for seed in args.seeds:
            bc_ckpt = Path(f"checkpoints/imitation_v2/bc_v2_n1500_seed{seed}.zip")
            for vname in args.variants:
                lr, ent = variant_specs[vname]
                ep_df, rows = _run_one(
                    variant_name=vname,
                    seed=seed,
                    train_maps=train_maps,
                    val_maps=val_maps,
                    bc_ckpt=bc_ckpt,
                    task=task,
                    warmup_steps=args.warmup_steps,
                    joint_steps=args.joint_steps,
                    eval_every=args.eval_every,
                    joint_lr=lr,
                    joint_ent_coef=ent,
                    ckpt_dir=args.ckpt_dir,
                )
                ep_all.append(ep_df)
                run_all.extend(rows)
                pd.DataFrame(run_all).to_csv(args.output_dir / "runs_progress.csv", index=False)

        full_ep = pd.concat(ep_all, ignore_index=True)
        runs_df = pd.DataFrame(run_all)
        full_ep.to_csv(args.output_dir / "episodes.csv", index=False)
        runs_df.to_csv(args.output_dir / "runs.csv", index=False)

        total_ts = args.warmup_steps + args.joint_steps
        final_ep = full_ep[full_ep["timesteps"] == total_ts]
        init_ep = full_ep[full_ep["timesteps"] == 0]

        paired_rows = []
        for vname in args.variants:
            for md in ("argmax", "sample", "argmax+mask+no_loop"):
                vf = final_ep[
                    (final_ep["method"] == vname) & (final_ep["inference_mode"] == md)
                ]
                vi = init_ep[
                    (init_ep["method"] == vname) & (init_ep["inference_mode"] == md)
                ]
                lo, hi = map_level_bootstrap_ci(vf, "success", seed=42)
                d, d_lo, d_hi = paired_map_bootstrap_diff_ci(vf, vi, "success", seed=42)
                paired_rows.append(
                    {
                        "method": vname,
                        "inference_mode": md,
                        "n_seeds": len(args.seeds),
                        "bc_init": float(vi["success"].mean()),
                        "final_val": float(vf["success"].mean()),
                        "boot_ci_low": lo,
                        "boot_ci_high": hi,
                        "final_minus_bc": d,
                        "diff_ci_low": d_lo,
                        "diff_ci_high": d_hi,
                    }
                )
        paired_df = pd.DataFrame(paired_rows)
        paired_df.to_csv(args.output_dir / "paired_vs_bc.csv", index=False)

        # Plot curves against naive Stage 4 warmstart & scratch
        naive_csv = Path("reports/ppo_compare_v2/learning_curves.csv")
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
        for ax, (md, title) in zip(
            axes, [("argmax", "Raw (argmax)"), ("sample", "Sampled (sample)")], strict=True
        ):
            if naive_csv.exists():
                ndf = pd.read_csv(naive_csv)
                for m, col, ls, lbl in [
                    ("ppo_warmstart", "#94a3b8", "--", "Naive BC+PPO (no warmup)"),
                    ("ppo_scratch", "#ea580c", ":", "PPO from scratch"),
                ]:
                    s = ndf[(ndf["method"] == m) & (ndf["inference_mode"] == md)].sort_values(
                        "timesteps"
                    )
                    ax.plot(
                        s["timesteps"] / 1000.0,
                        s["val_success_mean"] * 100.0,
                        color=col,
                        linestyle=ls,
                        marker="s",
                        linewidth=1.6,
                        label=lbl,
                    )
            for vname, col in [("warmup_lr3e4", "#0284c7"), ("warmup_gentle", "#16a34a")]:
                sub = (
                    full_ep[(full_ep["method"] == vname) & (full_ep["inference_mode"] == md)]
                    .groupby("timesteps", as_index=False)["success"]
                    .mean()
                    .sort_values("timesteps")
                )
                if not sub.empty:
                    ax.plot(
                        sub["timesteps"] / 1000.0,
                        sub["success"] * 100.0,
                        color=col,
                        marker="o",
                        linewidth=2.2,
                        label=vname,
                    )
            ax.set_xlabel("PPO Timesteps (thousands)")
            ax.set_title(title)
            ax.set_ylim(-3, 105)
            ax.grid(True, linestyle=":", alpha=0.5)
        axes[0].set_ylabel("Unseen Val Success (%)")
        axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, frameon=False)
        fig.suptitle(f"ATLAS Critic Warmup Comparison ({len(args.seeds)} seed(s), val)")
        fig.tight_layout()
        fig.savefig(args.output_dir / "critic_warmup_curves.png", dpi=160)
        plt.close(fig)

        print("\n=== Critic Warmup vs BC Init ===")
        print(paired_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
