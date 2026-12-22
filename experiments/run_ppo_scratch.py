"""Train a PPO-from-scratch baseline using the shared GridCNN architecture."""

from __future__ import annotations

import argparse
from pathlib import Path

from atlas.env import GridWorldEnv, TaskConfig, load_split
from atlas.rl import PolicyAgent, build_ppo_model
from atlas.utils import (
    PeakMemoryTracker,
    configure_runtime,
    load_yaml_config,
    set_global_seed,
    start_memory_guard,
)
from atlas.utils.eval import evaluate_agents, format_summary_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO-from-scratch baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/ppo_scratch.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    configure_runtime(cpu_threads=int(cfg.get("cpu_threads", 4)))
    stop_guard = start_memory_guard(limit_gb=float(cfg.get("memory_limit_gb", 9.0)))

    try:
        split_dir = Path(cfg["split_dir"])
        train_maps = load_split(split_dir, "train")
        test_maps = load_split(split_dir, "test")
        task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))
        include_phase = bool(cfg.get("include_hazard_phase", True))

        ppo_cfg = cfg["ppo"]
        seed = int(ppo_cfg.get("seed", 0))
        set_global_seed(seed)

        env = GridWorldEnv(
            maps=train_maps,
            task=task,
            include_hazard_phase=include_phase,
        )
        model = build_ppo_model(
            env,
            seed=seed,
            features_dim=int(ppo_cfg.get("features_dim", 128)),
            hidden_dim=int(ppo_cfg.get("hidden_dim", 64)),
            learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
            n_steps=int(ppo_cfg.get("n_steps", 512)),
            batch_size=int(ppo_cfg.get("batch_size", 64)),
            n_epochs=int(ppo_cfg.get("n_epochs", 10)),
            ent_coef=float(ppo_cfg.get("ent_coef", 0.01)),
            device=str(ppo_cfg.get("device", "cpu")),
        )

        out_dir = Path(cfg["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        total_ts = int(ppo_cfg.get("total_timesteps", 200_000))
        print(
            f"Training PPO-from-scratch for {total_ts} timesteps "
            f"on {len(train_maps)} train maps..."
        )
        with PeakMemoryTracker() as mem:
            model.learn(total_timesteps=total_ts)

        ckpt_path = out_dir / f"ppo_scratch_seed{seed}.zip"
        model.save(str(ckpt_path))
        print(f"Saved checkpoint to {ckpt_path} (train peak RSS: {mem.peak_gb:.3f} GB)")

        eval_seeds = [int(s) for s in cfg.get("eval_seeds", [0, 1, 2, 3, 4])]
        _, _, summary_df = evaluate_agents(
            agents={"ppo_scratch": lambda _: PolicyAgent(model, name="ppo_scratch")},
            maps=test_maps,
            seeds=eval_seeds,
            task=task,
            include_hazard_phase=include_phase,
            output_dir=out_dir / "eval_test",
        )
        print("\n=== PPO-from-Scratch Test Results ===")
        print(format_summary_markdown(summary_df, peak_rss_gb=mem.peak_gb))
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
