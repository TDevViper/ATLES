"""Generate the expert demonstration pool from train maps and run automated data checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from atlas.env import TaskConfig, load_split
from atlas.imitation import (
    action_distribution,
    check_observation_consistency,
    generate_expert_demos,
    save_demos,
    verify_demo_leakage,
)
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate A* expert demos on train split.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    configure_runtime(cpu_threads=int(cfg.get("cpu_threads", 4)))
    stop_guard = start_memory_guard(limit_gb=float(cfg.get("memory_limit_gb", 9.0)))

    try:
        split_dir = Path(cfg["split_dir"])
        demo_dir = Path(cfg["demo_dir"])
        include_phase = bool(cfg.get("include_hazard_phase", True))
        max_steps = int(cfg.get("max_steps", 100))
        task = TaskConfig(max_steps=max_steps)

        train_maps = load_split(split_dir, "train")
        val_maps = load_split(split_dir, "val")
        test_maps = load_split(split_dir, "test")

        print(f"Generating expert demos on {len(train_maps)} train maps...")
        episodes, dropped = generate_expert_demos(
            train_maps,
            task=task,
            include_hazard_phase=include_phase,
            source="astar",
            max_steps=max_steps,
        )

        # Automated data checks (Step 2 of Stage Guide)
        verify_demo_leakage(episodes, val_maps, test_maps)
        counts = action_distribution(episodes)
        lengths = np.array([ep.length for ep in episodes], dtype=int)
        is_consistent, n_conflicts, sample_conflicts = check_observation_consistency(episodes)

        save_demos(
            episodes,
            demo_dir,
            seed=0,
            include_hazard_phase=include_phase,
            dropped_maps=dropped,
            extra_metadata={
                "split_dir": str(split_dir),
                "consistent": is_consistent,
                "num_consistency_conflicts": n_conflicts,
            },
        )

        print(f"Saved {len(episodes)} episodes ({int(lengths.sum())} transitions) to {demo_dir}")
        print(f"Dropped maps: {len(dropped)}")
        if dropped:
            print(f"  {dropped[:10]}")
        print(f"Action counts: {counts}")
        print(
            f"Episode lengths: min={lengths.min()}, median={np.median(lengths):.1f}, "
            f"max={lengths.max()}, mean={lengths.mean():.2f}"
        )
        print(f"Observation consistency: consistent={is_consistent}, conflicts={n_conflicts}")
        if sample_conflicts:
            print(f"  Sample conflicts: {sample_conflicts[:3]}")
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
