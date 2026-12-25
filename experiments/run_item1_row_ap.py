"""Item 1: Add Row A' (lr=3e-4, no warmup, dist shaping, n_epochs=5, ent=0.0005, clip=0.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from atlas.env import GridWorldEnv, TaskConfig, load_split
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


def main() -> None:
    configure_runtime(cpu_threads=4)
    stop_guard = start_memory_guard(limit_gb=9.0)
    out_dir = Path("reports/task3_warmup_ablation")
    ckpt_dir = Path("checkpoints/task3_warmup_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seeds = [0, 1, 2, 3, 4]

    try:
        train_maps = load_split("data/generated/splits_v2", "train")
        val_maps = load_split("data/generated/splits_v2", "val")
        task = TaskConfig(max_steps=100)

        ap_chunks: list[pd.DataFrame] = []
        run_rows: list[dict] = []

        for seed in seeds:
            cache = out_dir / f"seed_{seed}_rowAp.csv"
            ckpt = ckpt_dir / f"Ap_lr3e4_nowarm_dist_ep5_seed{seed}.zip"
            if cache.exists() and ckpt.exists():
                print(f"[A' | seed={seed}] loaded cached {cache}", flush=True)
                ap_chunks.append(pd.read_csv(cache))
                continue

            set_global_seed(seed)
            bc_path = Path(f"checkpoints/imitation_v2/bc_v2_n1500_seed{seed}.zip")
            env = DistanceShapingWrapper(
                GridWorldEnv(maps=train_maps, task=task, include_hazard_phase=True),
                coef=0.1,
            )
            model = PPO.load(
                str(bc_path),
                env=env,
                device="cpu",
                learning_rate=3e-4,
                n_steps=512,
                batch_size=64,
                n_epochs=5,
                gamma=0.99,
                gae_lambda=0.95,
                ent_coef=0.0005,
                seed=seed,
            )
            model.clip_range = lambda _: 0.1

            with PeakMemoryTracker() as mem:
                model.learn(total_timesteps=100_000, reset_num_timesteps=False)
            model.save(str(ckpt))

            agents = {
                md: (lambda s, m=model, mode=md: WrappedPolicyAgent(m, mode=mode, seed=s))
                for md in MODES
            }
            ep_df, _, _ = evaluate_agents(
                agents=agents, maps=val_maps, seeds=[seed], task=task, include_hazard_phase=True
            )
            ep_df["row"] = "Ap_lr3e4_nowarm_dist_ep5"
            ep_df["train_seed"] = seed
            ep_df["inference_mode"] = ep_df["agent"]
            ep_df["peak_rss_gb"] = round(mem.peak_gb, 3)
            ep_df.to_csv(cache, index=False)
            ap_chunks.append(ep_df)

            for md in MODES:
                sr = float(ep_df.loc[ep_df["inference_mode"] == md, "success"].mean())
                run_rows.append(
                    {
                        "row": "Ap_lr3e4_nowarm_dist_ep5",
                        "seed": seed,
                        "inference_mode": md,
                        "val_success": sr,
                        "peak_rss_gb": round(mem.peak_gb, 3),
                    }
                )
            print(
                f"[A' | seed={seed}] "
                + " | ".join(
                    f"{md}={ep_df.loc[ep_df['inference_mode']==md,'success'].mean()*100:.1f}%"
                    for md in MODES
                )
                + f" | rss={mem.peak_gb:.2f}GB",
                flush=True,
            )
            del model, env
            cleanup_memory()

        ap_all = pd.concat(ap_chunks, ignore_index=True)
        ap_all.to_csv(out_dir / "row_Ap_episodes.csv", index=False)

        # Load A, B, C, D, E from existing Task 3 episodes.csv
        t3_ep = pd.read_csv(out_dir / "episodes.csv")
        comp_rows = []
        for md in MODES:
            ap_m = ap_all[ap_all["inference_mode"] == md]
            a_m = t3_ep[(t3_ep["row"] == "A_lr3e4_nowarm_dist") & (t3_ep["inference_mode"] == md)]
            b_m = t3_ep[(t3_ep["row"] == "B_lr3e5_nowarm_dist") & (t3_ep["inference_mode"] == md)]
            c_m = t3_ep[(t3_ep["row"] == "C_lr3e4_warm_dist") & (t3_ep["inference_mode"] == md)]
            d_m = t3_ep[(t3_ep["row"] == "D_lr3e5_warm_dist") & (t3_ep["inference_mode"] == md)]
            bc_m = t3_ep[(t3_ep["row"] == "BC_init") & (t3_ep["inference_mode"] == md)]

            lo, hi = map_level_bootstrap_ci(ap_m, "success", seed=42)
            contrasts = [
                ("Ap_minus_A", ap_m, a_m),
                ("B_minus_Ap", b_m, ap_m),
                ("C_minus_Ap", c_m, ap_m),
                ("D_minus_B", d_m, b_m),
                ("Ap_minus_BC", ap_m, bc_m),
            ]
            row_out = {
                "inference_mode": md,
                "Ap_mean": float(ap_m["success"].mean()),
                "Ap_ci_lo": lo,
                "Ap_ci_hi": hi,
                "A_mean": float(a_m["success"].mean()),
                "B_mean": float(b_m["success"].mean()),
                "C_mean": float(c_m["success"].mean()),
                "D_mean": float(d_m["success"].mean()),
            }
            for cname, df1, df2 in contrasts:
                d, d_lo, d_hi = paired_map_bootstrap_diff_ci(df1, df2, "success", seed=42)
                row_out[cname] = f"{d*100:+.1f}% [{d_lo*100:+.1f}%, {d_hi*100:+.1f}%]"
                row_out[f"{cname}_excl0"] = bool(d_lo > 0.0 or d_hi < 0.0)
            comp_rows.append(row_out)

        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(out_dir / "row_Ap_contrasts.csv", index=False)
        write_provenance(
            out_dir,
            config_path="cli:run_item1_row_ap.py (lr=3e-4, n_epochs=5, ent=0.0005, clip=0.1)",
            seeds=seeds,
            extra={"peak_rss_gb": float(np.nanmax(ap_all["peak_rss_gb"].to_numpy()))},
        )
        print("\n=== ITEM 1: ROW A' PAIRED CONTRASTS (VAL, 5 SEEDS, 100k STEPS) ===")
        print(comp_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
