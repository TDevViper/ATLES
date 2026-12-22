"""Generate fixed family-split maps and record the baseline comparison table."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from atlas.baselines import Agent, AStarAgent, RandomAgent, RuleAgent
from atlas.env import Difficulty, TaskConfig, generate_splits, load_split, save_splits
from atlas.utils import configure_runtime, load_yaml_config, start_memory_guard
from atlas.utils.eval import evaluate_agents, format_summary_markdown

AGENT_REGISTRY: dict[str, Callable[[int], Agent]] = {
    "random": lambda seed: RandomAgent(seed=seed),
    "rule": lambda seed: RuleAgent(seed=seed),
    "static_astar": lambda seed: AStarAgent(avoid_traps=True, use_spacetime=False),
    "astar": lambda seed: AStarAgent(avoid_traps=True, use_spacetime=True),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ATLAS baseline evaluation.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baselines.yaml"),
        help="Path to YAML experiment config.",
    )
    parser.add_argument(
        "--regen",
        action="store_true",
        help="Regenerate map splits even if they already exist on disk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)

    configure_runtime(cpu_threads=int(cfg.get("cpu_threads", 4)))
    stop_guard = start_memory_guard(limit_gb=float(cfg.get("memory_limit_gb", 9.0)))

    try:
        ds_cfg = cfg["dataset"]
        split_dir = Path(ds_cfg["output_dir"])
        eval_cfg = cfg["evaluation"]
        eval_split = str(eval_cfg["split"])

        if args.regen or not (split_dir / f"{eval_split}.json").exists():
            difficulties = [Difficulty(d) for d in ds_cfg["difficulties"]]
            splits = generate_splits(
                difficulties=difficulties,
                families_per_difficulty={
                    k: int(v) for k, v in ds_cfg["families_per_difficulty"].items()
                },
                variants_per_family=int(ds_cfg["variants_per_family"]),
                size=int(ds_cfg["grid_size"]),
                master_seed=int(ds_cfg["master_seed"]),
            )
            save_splits(splits, split_dir, metadata={"config": str(args.config), **ds_cfg})
            print(f"Generated and saved fixed map splits to {split_dir}")
            for name, maps in splits.items():
                n_fams = len({m.family_id for m in maps})
                print(f"  - {name}: {len(maps)} maps across {n_fams} unique families")
        else:
            print(f"Loaded existing fixed map splits from {split_dir}")

        test_maps = load_split(split_dir, eval_split)
        task = TaskConfig(max_steps=int(ds_cfg.get("max_steps", 100)))
        agent_names = [str(a) for a in eval_cfg["agents"]]
        agents = {name: AGENT_REGISTRY[name] for name in agent_names}
        seeds = [int(s) for s in eval_cfg["seeds"]]
        output_dir = Path(eval_cfg["output_dir"])

        _, _, summary_df = evaluate_agents(
            agents=agents,
            maps=test_maps,
            seeds=seeds,
            task=task,
            include_hazard_phase=bool(eval_cfg.get("include_hazard_phase", True)),
            output_dir=output_dir,
        )

        peak_gb = float(summary_df["peak_rss_gb"].max())
        print("\n=== Baseline Results ===")
        print(format_summary_markdown(summary_df, peak_rss_gb=peak_gb))
        print(f"Saved CSVs and Markdown table to {output_dir}")
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
