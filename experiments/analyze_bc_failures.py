"""Render concrete BC failure episodes and diagnose failure modes."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from atlas.env import GridWorldEnv, TaskConfig, load_split
from atlas.env.types import ACTION_NAMES
from atlas.utils import load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze concrete BC failure episodes.")
    parser.add_argument("--config", type=Path, default=Path("configs/imitation.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-examples", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    maps = load_split(cfg["split_dir"], args.split)
    include_phase = bool(cfg.get("include_hazard_phase", True))
    task = TaskConfig(max_steps=int(cfg.get("max_steps", 100)))

    model = PPO.load(str(args.checkpoint), device="cpu")
    env = GridWorldEnv(
        maps=maps,
        task=task,
        render_mode="ansi",
        include_hazard_phase=include_phase,
    )

    out_dir = Path(cfg["outputs"]["failure_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {"goal": 0, "trap": 0, "hazard": 0, "timeout": 0}
    examples: list[str] = []

    for idx, spec in enumerate(maps):
        obs, _ = env.reset(seed=spec.seed, options={"map_index": idx})
        actions_taken: list[str] = []
        positions = [env.agent_pos]
        terminated = False
        truncated = False
        info = {}
        while not (terminated or truncated):
            act, _ = model.predict(obs, deterministic=True)
            a_int = int(act.item())
            actions_taken.append(ACTION_NAMES[a_int])
            obs, _, terminated, truncated, info = env.step(a_int)
            positions.append(env.agent_pos)

        reason = str(info["termination_reason"])
        counts[reason] = counts.get(reason, 0) + 1

        if reason != "goal" and len(examples) < args.max_examples:
            unique_pos = len(set(positions))
            revisit_ratio = 1.0 - (unique_pos / max(1, len(positions)))
            block = [
                f"### Failure {len(examples) + 1}: `{spec.map_id}` ({spec.difficulty.value})",
                f"- **Reason**: `{reason}` | **Steps**: {info['steps']} (A*: {spec.astar_steps}) "
                f"| **Revisit ratio**: {revisit_ratio:.2f} | **Has key**: {info['has_key']}",
                f"- **Last 12 actions**: `{actions_taken[-12:]}`",
                "```text",
                str(env.render()),
                "```",
            ]
            examples.append("\n".join(block))

    report_lines = [
        f"# BC Failure Analysis ({args.checkpoint.name} on `{args.split}`)",
        "",
        f"Outcome counts across {len(maps)} maps: {counts}",
        "",
        *examples,
    ]
    report_path = out_dir / "failure_examples.md"
    report_path.write_text("\n\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Outcome counts: {counts}")
    print(f"Saved {len(examples)} rendered failure examples to {report_path}")


if __name__ == "__main__":
    main()
