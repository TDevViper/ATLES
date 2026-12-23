"""Task 2: Archetype & difficulty x archetype breakdown on val + seen vs unseen (bc_n1500)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

from atlas.env import TaskConfig, load_split
from atlas.imitation import build_nested_subsets, load_demos
from atlas.rl.wrappers import WrappedPolicyAgent
from atlas.utils import configure_runtime, start_memory_guard
from atlas.utils.eval import evaluate_agents, map_level_bootstrap_ci
from atlas.utils.provenance import write_provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 2: Archetype breakdown on val.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--output-dir", type=Path, default=Path("reports/task2_archetypes"))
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
        val_arch = {m.map_id: m.archetype for m in val_maps}
        tr_arch = {m.map_id: m.archetype for m in train_maps}
        task = TaskConfig(max_steps=100)

        modes = ("argmax", "argmax+mask+no_loop")
        val_chunks: list[pd.DataFrame] = []
        seen_chunks: list[pd.DataFrame] = []

        for seed in args.seeds:
            model = PPO.load(
                f"checkpoints/imitation_v2/bc_v2_n1500_seed{seed}.zip", device="cpu"
            )
            agents = {
                md: (lambda s, m=model, mode=md: WrappedPolicyAgent(m, mode=mode, seed=s))
                for md in modes
            }
            v_ep, _, _ = evaluate_agents(
                agents=agents, maps=val_maps, seeds=[seed], task=task, include_hazard_phase=True
            )
            v_ep["archetype"] = v_ep["map_id"].map(val_arch)
            v_ep["train_seed"] = seed
            v_ep["split_eval"] = "val"
            val_chunks.append(v_ep)

            # Balanced seen subset from exact k=1500 training demos (max 16/archetype for speed)
            sub_eps = build_nested_subsets(all_demos, [1500], seed=seed)[1500]
            seen_maps = []
            counts: dict[str, int] = {}
            for ep in sub_eps:
                spec = map_by_id[ep.map_id]
                if counts.get(spec.archetype, 0) < 20:
                    seen_maps.append(spec)
                    counts[spec.archetype] = counts.get(spec.archetype, 0) + 1
            s_ep, _, _ = evaluate_agents(
                agents=agents, maps=seen_maps, seeds=[seed], task=task, include_hazard_phase=True
            )
            s_ep["archetype"] = s_ep["map_id"].map(tr_arch)
            s_ep["train_seed"] = seed
            s_ep["split_eval"] = "seen_subset"
            seen_chunks.append(s_ep)

        val_df = pd.concat(val_chunks, ignore_index=True)
        seen_df = pd.concat(seen_chunks, ignore_index=True)
        val_df.to_csv(args.output_dir / "val_episodes.csv", index=False)
        seen_df.to_csv(args.output_dir / "seen_episodes.csv", index=False)

        # Table 1: per archetype (seen vs unseen val, raw & wrapped)
        arch_rows = []
        for md in modes:
            for arch in sorted(val_df["archetype"].unique()):
                vf = val_df[(val_df["agent"] == md) & (val_df["archetype"] == arch)]
                sf = seen_df[(seen_df["agent"] == md) & (seen_df["archetype"] == arch)]
                v_lo, v_hi = map_level_bootstrap_ci(vf, "success", seed=42)
                s_lo, s_hi = map_level_bootstrap_ci(sf, "success", seed=42)
                note = "locked_room == keys_doors" if arch == "locked_room" else ""
                arch_rows.append(
                    {
                        "inference_mode": md,
                        "archetype": arch,
                        "n_val_maps": int(vf["map_id"].nunique()),
                        "n_seen_maps_per_seed": int(sf["map_id"].nunique() // len(args.seeds))
                        if len(sf)
                        else 0,
                        "seen_success": float(sf["success"].mean()),
                        "seen_ci_low": s_lo,
                        "seen_ci_high": s_hi,
                        "val_success": float(vf["success"].mean()),
                        "val_ci_low": v_lo,
                        "val_ci_high": v_hi,
                        "gap_seen_minus_val": float(sf["success"].mean() - vf["success"].mean()),
                        "note": note,
                    }
                )
        arch_df = pd.DataFrame(arch_rows)
        arch_df.to_csv(args.output_dir / "by_archetype.csv", index=False)

        # Table 2: difficulty x archetype on val
        da_rows = []
        for md in modes:
            for (diff, arch), grp in val_df[val_df["agent"] == md].groupby(
                ["difficulty", "archetype"]
            ):
                lo, hi = map_level_bootstrap_ci(grp, "success", seed=42)
                da_rows.append(
                    {
                        "inference_mode": md,
                        "difficulty": diff,
                        "archetype": arch,
                        "n_val_maps": int(grp["map_id"].nunique()),
                        "val_success": float(grp["success"].mean()),
                        "val_ci_low": lo,
                        "val_ci_high": hi,
                        "timeout_rate": float((grp["termination_reason"] == "timeout").mean()),
                        "note": "locked_room == keys_doors" if arch == "locked_room" else "",
                    }
                )
        da_df = pd.DataFrame(da_rows)
        da_df.to_csv(args.output_dir / "by_difficulty_x_archetype.csv", index=False)

        # Mean oracle path length per difficulty on val (diagnoses static vs keys_doors)
        pl_rows = []
        for diff in sorted({m.difficulty.value for m in val_maps}):
            dm = [m for m in val_maps if m.difficulty.value == diff]
            pl_rows.append(
                {
                    "difficulty": diff,
                    "n_maps": len(dm),
                    "mean_astar_steps": sum(m.astar_steps or 0 for m in dm) / len(dm),
                    "mean_wall_frac": sum((m.grid == 1).mean() for m in dm) / len(dm),
                }
            )
        pl_df = pd.DataFrame(pl_rows)
        pl_df.to_csv(args.output_dir / "val_difficulty_stats.csv", index=False)

        write_provenance(
            args.output_dir,
            config_path="configs/imitation_v2.yaml (bc_v2_n1500 checkpoints)",
            seeds=args.seeds,
        )

        print("\n=== TASK 2: PER-ARCHETYPE (SEEN vs UNSEEN VAL, 5 SEEDS) ===")
        print(arch_df.to_string(index=False))
        print("\n=== TASK 2: DIFFICULTY x ARCHETYPE (VAL, 5 SEEDS) ===")
        print(da_df.to_string(index=False))
        print("\n=== VAL DIFFICULTY STRUCTURAL STATS ===")
        print(pl_df.to_string(index=False))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
