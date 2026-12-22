"""Stage 4: Matched PPO-from-scratch vs BC-warm-started PPO on val (5 seeds)."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from atlas.env import GridWorldEnv, MapSpec, TaskConfig, load_split
from atlas.rl import build_ppo_model
from atlas.rl.wrappers import WrappedPolicyAgent
from atlas.utils import (
    PeakMemoryTracker,
    cleanup_memory,
    configure_runtime,
    load_yaml_config,
    set_global_seed,
    start_memory_guard,
)
from atlas.utils.eval import (
    evaluate_agents,
    map_level_bootstrap_ci,
    paired_map_bootstrap_diff_ci,
)


class DistanceShapingWrapper(gym.Wrapper):
    """Adds potential-based Manhattan distance shaping toward the goal."""

    def __init__(self, env: GridWorldEnv, coef: float = 0.1) -> None:
        super().__init__(env)
        self.coef = coef
        self._prev_dist = 0

    def _dist(self) -> int:
        ar, ac = self.unwrapped.agent_pos
        gr, gc = self.unwrapped.current_map.goal
        return abs(ar - gr) + abs(ac - gc)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_dist = self._dist()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        cur_dist = self._dist()
        shaped = float(reward) + self.coef * float(self._prev_dist - cur_dist)
        self._prev_dist = cur_dist
        return obs, shaped, terminated, truncated, info


def _eval_modes(
    model: PPO,
    val_maps: list[MapSpec],
    *,
    task: TaskConfig,
    include_phase: bool,
    seed: int,
    method: str,
    step: int,
    modes: tuple[str, ...] = ("argmax", "sample", "argmax+mask+no_loop"),
) -> pd.DataFrame:
    agents = {
        mode: (lambda s, m=model, md=mode: WrappedPolicyAgent(m, mode=md, seed=s))
        for mode in modes
    }
    ep_df, _, _ = evaluate_agents(
        agents=agents,
        maps=val_maps,
        seeds=[seed],
        task=task,
        include_hazard_phase=include_phase,
    )
    ep_df["method"] = method
    ep_df["train_seed"] = seed
    ep_df["timesteps"] = step
    ep_df["inference_mode"] = ep_df["agent"]
    return ep_df


def _plot_learning_curves(
    curve_df: pd.DataFrame,
    out_path: Path,
    baselines_csv: Path | None = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    mode_panels = [
        ("argmax", "Raw Policy (argmax)"),
        ("sample", "Sampled Policy (sample)"),
    ]
    colors = {"ppo_scratch": "#ea580c", "ppo_warmstart": "#2563eb"}
    labels = {"ppo_scratch": "PPO from scratch", "ppo_warmstart": "BC + PPO (warm start)"}

    for ax, (mode, title) in zip(axes, mode_panels, strict=True):
        sub = curve_df[curve_df["inference_mode"] == mode]
        for method in ("ppo_warmstart", "ppo_scratch"):
            m_sub = sub[sub["method"] == method].sort_values("timesteps")
            if m_sub.empty:
                continue
            x = m_sub["timesteps"].to_numpy(float) / 1000.0
            y = m_sub["val_success_mean"].to_numpy(float) * 100.0
            lo = m_sub["boot_ci_low"].to_numpy(float) * 100.0
            hi = m_sub["boot_ci_high"].to_numpy(float) * 100.0
            ax.plot(
                x, y, marker="o", linewidth=2.2, color=colors[method], label=labels[method]
            )
            ax.fill_between(x, lo, hi, color=colors[method], alpha=0.18)

        if baselines_csv is not None and baselines_csv.exists():
            macro = pd.read_csv(baselines_csv).groupby("agent")["success_rate_mean"].mean()
            for agent_name, color, ls, lbl in [
                ("astar", "#16a34a", "-.", "A* oracle"),
                ("rule", "#64748b", "--", "Rule (dev_test)"),
                ("random", "#dc2626", ":", "Random (dev_test)"),
            ]:
                if agent_name in macro.index:
                    v = float(macro[agent_name]) * 100.0
                    ax.axhline(
                        v, color=color, linestyle=ls, linewidth=1.1, label=f"{lbl} ({v:.1f}%)"
                    )

        ax.set_xlabel("PPO Environment Timesteps (thousands)")
        ax.set_title(title)
        ax.set_ylim(-3, 105)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Unseen Val Success Rate (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, frameon=False)
    fig.suptitle(
        "ATLAS Stage 4: BC + PPO vs PPO from Scratch (AgentReadoutVIN, 5 seeds, shaped r)",
        fontsize=12,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run matched PPO-from-scratch vs BC-warm-started PPO on val."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/ppo_compare_v2.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    configure_runtime(cpu_threads=int(cfg.get("cpu_threads", 4)))
    stop_guard = start_memory_guard(limit_gb=float(cfg.get("memory_limit_gb", 9.0)))

    try:
        split_dir = Path(cfg["split_dir"])
        train_maps = load_split(split_dir, "train")
        val_maps = load_split(split_dir, "val")
        task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))
        include_phase = bool(cfg.get("include_hazard_phase", True))
        shaping_coef = float(cfg.get("shaping_coef", 0.1))

        bc_ckpt_dir = Path(cfg["bc_ckpt_dir"])
        bc_k = int(cfg["bc_demo_count"])

        ppo_cfg = cfg["ppo"]
        total_ts = int(ppo_cfg["total_timesteps"])
        eval_every = int(ppo_cfg["eval_every_steps"])
        seeds = [int(s) for s in ppo_cfg["seeds"]]
        lr = float(ppo_cfg["learning_rate"])
        n_steps = int(ppo_cfg["n_steps"])
        batch_size = int(ppo_cfg["batch_size"])
        n_epochs = int(ppo_cfg["n_epochs"])
        gamma = float(ppo_cfg["gamma"])
        gae_lambda = float(ppo_cfg["gae_lambda"])
        ent_coef = float(ppo_cfg["ent_coef"])
        device = str(ppo_cfg.get("device", "cpu"))

        report_dir = Path(cfg["outputs"]["report_dir"])
        ckpt_dir = Path(cfg["outputs"]["checkpoints_dir"])
        report_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        assert total_ts % eval_every == 0, "total_timesteps must be divisible by eval_every_steps"
        n_chunks = total_ts // eval_every

        all_ep_chunks: list[pd.DataFrame] = []
        run_rows: list[dict] = []

        for seed in seeds:
            bc_path = bc_ckpt_dir / f"bc_v2_n{bc_k}_seed{seed}.zip"
            if not bc_path.exists():
                raise FileNotFoundError(f"Missing BC checkpoint for warm start: {bc_path}")

            for method in ("ppo_warmstart", "ppo_scratch"):
                set_global_seed(seed)
                env = DistanceShapingWrapper(
                    GridWorldEnv(
                        maps=train_maps,
                        task=task,
                        include_hazard_phase=include_phase,
                    ),
                    coef=shaping_coef,
                )

                if method == "ppo_warmstart":
                    model = PPO.load(
                        str(bc_path),
                        env=env,
                        device=device,
                        learning_rate=lr,
                        n_steps=n_steps,
                        batch_size=batch_size,
                        n_epochs=n_epochs,
                        gamma=gamma,
                        gae_lambda=gae_lambda,
                        ent_coef=ent_coef,
                        seed=seed,
                    )
                else:
                    model = build_ppo_model(
                        env,
                        arch=str(ppo_cfg.get("arch", "agent_vin")),
                        channels=int(ppo_cfg.get("channels", 32)),
                        n_layers=int(ppo_cfg.get("n_layers", 6)),
                        features_dim=int(ppo_cfg.get("features_dim", 64)),
                        hidden_dim=int(ppo_cfg.get("hidden_dim", 64)),
                        learning_rate=lr,
                        n_steps=n_steps,
                        batch_size=batch_size,
                        n_epochs=n_epochs,
                        gamma=gamma,
                        gae_lambda=gae_lambda,
                        ent_coef=ent_coef,
                        seed=seed,
                        device=device,
                    )

                print(f"\n[{method} | seed={seed}] total={total_ts} steps, eval every {eval_every}")
                with PeakMemoryTracker() as mem:
                    # Evaluate at step 0 BEFORE any PPO updates (fair starting point!)
                    ep0 = _eval_modes(
                        model,
                        val_maps,
                        task=task,
                        include_phase=include_phase,
                        seed=seed,
                        method=method,
                        step=0,
                    )
                    all_ep_chunks.append(ep0)
                    for mode in ("argmax", "sample", "argmax+mask+no_loop"):
                        sr = float(ep0.loc[ep0["inference_mode"] == mode, "success"].mean())
                        run_rows.append(
                            {
                                "method": method,
                                "seed": seed,
                                "timesteps": 0,
                                "inference_mode": mode,
                                "val_success": sr,
                                "peak_rss_gb": round(mem.peak_gb, 3),
                            }
                        )
                    sr0_raw = float(ep0.loc[ep0["inference_mode"] == "argmax", "success"].mean())
                    sr0_smp = float(ep0.loc[ep0["inference_mode"] == "sample", "success"].mean())
                    print(
                        f"  step=     0 | argmax={sr0_raw*100:5.1f}% | sample={sr0_smp*100:5.1f}%"
                    )

                    cur_step = 0
                    for _ in range(n_chunks):
                        model.learn(total_timesteps=eval_every, reset_num_timesteps=False)
                        cur_step += eval_every
                        ep_c = _eval_modes(
                            model,
                            val_maps,
                            task=task,
                            include_phase=include_phase,
                            seed=seed,
                            method=method,
                            step=cur_step,
                        )
                        all_ep_chunks.append(ep_c)
                        for mode in ("argmax", "sample", "argmax+mask+no_loop"):
                            sr = float(ep_c.loc[ep_c["inference_mode"] == mode, "success"].mean())
                            run_rows.append(
                                {
                                    "method": method,
                                    "seed": seed,
                                    "timesteps": cur_step,
                                    "inference_mode": mode,
                                    "val_success": sr,
                                    "peak_rss_gb": round(mem.peak_gb, 3),
                                }
                            )
                        sr_raw = float(
                            ep_c.loc[ep_c["inference_mode"] == "argmax", "success"].mean()
                        )
                        sr_smp = float(
                            ep_c.loc[ep_c["inference_mode"] == "sample", "success"].mean()
                        )
                        sr_wrp = float(
                            ep_c.loc[
                                ep_c["inference_mode"] == "argmax+mask+no_loop", "success"
                            ].mean()
                        )
                        print(
                            f"  step={cur_step:6d} | argmax={sr_raw*100:5.1f}% | "
                            f"sample={sr_smp*100:5.1f}% | wrapped={sr_wrp*100:5.1f}% | "
                            f"rss={mem.peak_gb:.2f}GB"
                        )

                ckpt_out = ckpt_dir / f"{method}_seed{seed}.zip"
                model.save(str(ckpt_out))
                pd.DataFrame(run_rows).to_csv(report_dir / "runs_progress.csv", index=False)
                del model, env
                cleanup_memory()

        full_ep = pd.concat(all_ep_chunks, ignore_index=True)
        runs_df = pd.DataFrame(run_rows)
        full_ep.to_csv(report_dir / "episodes.csv", index=False)
        runs_df.to_csv(report_dir / "runs.csv", index=False)

        # Learning curve summary
        curve_rows = []
        for (method, mode, step), grp in full_ep.groupby(
            ["method", "inference_mode", "timesteps"]
        ):
            rgrp = runs_df[
                (runs_df["method"] == method)
                & (runs_df["inference_mode"] == mode)
                & (runs_df["timesteps"] == step)
            ]
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=42 + int(step))
            pr_succ = grp.loc[grp["success"] == 1, "path_ratio"].dropna()
            curve_rows.append(
                {
                    "method": method,
                    "inference_mode": mode,
                    "is_raw": mode == "argmax",
                    "timesteps": int(step),
                    "val_success_mean": float(grp["success"].mean()),
                    "val_success_std": (
                        float(rgrp["val_success"].std(ddof=1)) if len(rgrp) > 1 else 0.0
                    ),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                    "timeout_rate": float((grp["termination_reason"] == "timeout").mean()),
                    "trap_rate": float(grp["hit_trap"].mean()),
                    "hazard_rate": float(grp["hit_hazard"].mean()),
                    "path_ratio_succ": float(pr_succ.mean()) if len(pr_succ) > 0 else np.nan,
                    "peak_rss_gb": float(rgrp["peak_rss_gb"].max()),
                }
            )
        curve_df = pd.DataFrame(curve_rows).sort_values(["inference_mode", "method", "timesteps"])
        curve_df.to_csv(report_dir / "learning_curves.csv", index=False)

        # Final-step paired comparison (warmstart - scratch) & (warmstart - BC step 0)
        final_ep = full_ep[full_ep["timesteps"] == total_ts]
        init_ep = full_ep[(full_ep["method"] == "ppo_warmstart") & (full_ep["timesteps"] == 0)]
        paired_rows = []
        for mode in ("argmax", "sample", "argmax+mask+no_loop"):
            ws_f = final_ep[
                (final_ep["method"] == "ppo_warmstart") & (final_ep["inference_mode"] == mode)
            ]
            sc_f = final_ep[
                (final_ep["method"] == "ppo_scratch") & (final_ep["inference_mode"] == mode)
            ]
            bc_0 = init_ep[init_ep["inference_mode"] == mode]
            d_sc, lo_sc, hi_sc = paired_map_bootstrap_diff_ci(ws_f, sc_f, "success", seed=42)
            d_bc, lo_bc, hi_bc = paired_map_bootstrap_diff_ci(ws_f, bc_0, "success", seed=43)
            paired_rows.append(
                {
                    "inference_mode": mode,
                    "warmstart_final": float(ws_f["success"].mean()),
                    "scratch_final": float(sc_f["success"].mean()),
                    "bc_init": float(bc_0["success"].mean()),
                    "ws_minus_scratch": d_sc,
                    "ws_minus_scratch_ci_low": lo_sc,
                    "ws_minus_scratch_ci_high": hi_sc,
                    "ws_minus_bc": d_bc,
                    "ws_minus_bc_ci_low": lo_bc,
                    "ws_minus_bc_ci_high": hi_bc,
                }
            )
        paired_df = pd.DataFrame(paired_rows)
        paired_df.to_csv(report_dir / "paired_final_comparison.csv", index=False)

        # Per-difficulty breakdown at final step
        diff_rows = []
        for (method, mode, diff), grp in final_ep.groupby(
            ["method", "inference_mode", "difficulty"]
        ):
            lo, hi = map_level_bootstrap_ci(grp, "success", seed=99)
            diff_rows.append(
                {
                    "method": method,
                    "inference_mode": mode,
                    "difficulty": diff,
                    "val_success_mean": float(grp["success"].mean()),
                    "boot_ci_low": lo,
                    "boot_ci_high": hi,
                }
            )
        pd.DataFrame(diff_rows).to_csv(report_dir / "final_by_difficulty.csv", index=False)

        _plot_learning_curves(
            curve_df,
            report_dir / "ppo_warmstart_vs_scratch.png",
            Path(cfg["outputs"]["baselines_summary"]),
        )

        print("\n=== Final Paired Comparison on val (100k steps, 5 seeds) ===")
        print(paired_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
