"""Compare obs-only inference wrappers on val with paired map-level bootstrap 95% CIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from atlas.env import TaskConfig, load_split
from atlas.rl.wrappers import WRAPPER_MODES, WrappedPolicyAgent
from atlas.utils import load_yaml_config
from atlas.utils.eval import (
    evaluate_agents,
    map_level_bootstrap_ci,
    paired_map_bootstrap_diff_ci,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate obs-only inference wrappers on val.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation_v2.yaml"))
    parser.add_argument("--demo-count", type=int, default=1500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    val_maps = load_split(cfg["split_dir"], "val")
    task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))
    ckpt_dir = Path(cfg["outputs"]["checkpoints_dir"])
    out_dir = Path(cfg["outputs"]["wrapper_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in cfg["bc"]["seeds"]]

    all_chunks: list[pd.DataFrame] = []
    for seed in seeds:
        ckpt = ckpt_dir / f"bc_v2_n{args.demo_count}_seed{seed}.zip"
        model = PPO.load(str(ckpt), device="cpu")
        agents = {
            mode: (lambda s, m=model, md=mode: WrappedPolicyAgent(m, mode=md, seed=s))
            for mode in WRAPPER_MODES
        }
        ep_df, _, _ = evaluate_agents(
            agents=agents,
            maps=val_maps,
            seeds=[seed],
            task=task,
            include_hazard_phase=bool(cfg.get("include_hazard_phase", True)),
        )
        ep_df["train_seed"] = seed
        all_chunks.append(ep_df)

    full_df = pd.concat(all_chunks, ignore_index=True)
    full_df.to_csv(out_dir / "episodes.csv", index=False)

    base_df = full_df[full_df["agent"] == "argmax"]
    base_trap = float(base_df["hit_trap"].mean())
    rows = []
    for mode in WRAPPER_MODES:
        mdf = full_df[full_df["agent"] == mode]
        seed_sr = mdf.groupby("train_seed")["success"].mean()
        lo, hi = map_level_bootstrap_ci(mdf, "success", seed=42)
        if mode == "argmax":
            diff, d_lo, d_hi = 0.0, 0.0, 0.0
            beats_argmax = False
        else:
            diff, d_lo, d_hi = paired_map_bootstrap_diff_ci(mdf, base_df, "success", seed=42)
            beats_argmax = bool(d_lo > 0.0)
        trap_rate = float(mdf["hit_trap"].mean())
        rows.append(
            {
                "mode": mode,
                "is_raw": mode == "argmax",
                "val_success_mean": float(mdf["success"].mean()),
                "val_success_std": float(seed_sr.std(ddof=1)) if len(seed_sr) > 1 else 0.0,
                "boot_ci_low": lo,
                "boot_ci_high": hi,
                "diff_vs_argmax": diff,
                "paired_diff_ci_low": d_lo,
                "paired_diff_ci_high": d_hi,
                "beats_argmax_ci_excl_zero": beats_argmax,
                "timeout_rate": float((mdf["termination_reason"] == "timeout").mean()),
                "trap_rate": trap_rate,
                "trap_delta_vs_argmax": trap_rate - base_trap,
                "hazard_rate": float(mdf["hit_hazard"].mean()),
                "path_ratio_succ": float(
                    mdf.loc[mdf["success"] == 1, "path_ratio"].dropna().mean()
                )
                if (mdf["success"] == 1).any()
                else np.nan,
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    print(f"\n=== Obs-Only Wrapper Comparison on val (k={args.demo_count}, 5 seeds) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
