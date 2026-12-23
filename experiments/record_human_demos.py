"""Interactive terminal recorder for human demos on train maps (stratified A* order)."""

from __future__ import annotations

import argparse
import sys
import termios
import tty
from pathlib import Path

import numpy as np

from atlas.env import Action, GridWorldEnv, TaskConfig, load_split
from atlas.imitation import (
    DemoEpisode,
    build_nested_subsets,
    load_demos,
    save_demos,
    verify_demo_leakage,
)
from atlas.utils import set_global_seed

KEY_TO_ACTION: dict[str, Action] = {
    "w": Action.UP,
    "s": Action.DOWN,
    "a": Action.LEFT,
    "d": Action.RIGHT,
    "e": Action.INTERACT,
    " ": Action.INTERACT,
}


def read_key() -> str:
    """Read a single keypress (including arrow keys) from stdin in raw mode."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            sys.stdin.read(1)
            ch3 = sys.stdin.read(1)
            arrows = {"A": "w", "B": "s", "D": "a", "C": "d"}
            return arrows.get(ch3, "")
        return ch.lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record human demos in stratified A* order.")
    parser.add_argument("--split-dir", type=Path, default=Path("data/generated/splits_v2"))
    parser.add_argument(
        "--astar-demo-dir", type=Path, default=Path("data/generated/demos_astar_v2")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/generated/demos_human_v2"))
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed, seed_torch=False)
    train_maps = load_split(args.split_dir, "train")
    val_maps = load_split(args.split_dir, "val")
    dev_test_maps = load_split(args.split_dir, "dev_test")
    map_by_id = {m.map_id: m for m in train_maps}

    # Exact SAME difficulty-stratified, family-interleaved ordering as A* subsets!
    astar_eps, _ = load_demos(args.astar_demo_dir)
    ordered = build_nested_subsets(astar_eps, [args.episodes], seed=args.seed)[args.episodes]
    selected_maps = [map_by_id[ep.map_id] for ep in ordered]

    task = TaskConfig(max_steps=args.max_steps)
    env = GridWorldEnv(
        maps=selected_maps,
        task=task,
        render_mode="ansi",
        include_hazard_phase=True,
    )

    recorded: list[DemoEpisode] = []
    skipped = 0
    failed = 0

    print("=== ATLAS Human Demonstration Recorder (E2, Stratified Match to A*) ===")
    print("Controls: WASD / Arrows = move | E / Space = interact | R = skip | Q = quit & save")
    print(f"Order: EXACT stratified prefix (seed={args.seed}, k={args.episodes}) of TRAIN maps.\n")

    for i, spec in enumerate(selected_maps):
        obs, info = env.reset(seed=spec.seed, options={"map_index": i})
        obs_buf: list[np.ndarray] = []
        act_buf: list[int] = []
        terminated = False
        truncated = False
        aborted = False
        quit_all = False

        while not (terminated or truncated):
            print("\033[2J\033[H", end="")
            print(
                f"Episode {i + 1}/{len(selected_maps)} | {spec.map_id} ({spec.difficulty.value}) "
                f"| Step {env.steps}/{args.max_steps} | Has Key: {env.has_key}"
            )
            print("A=agent G=goal K=key D=door T=trap H=hazard #=wall")
            print(env.render())
            print("\nMove (WASD/Arrows), Interact (E/Space), Skip (R), Quit (Q):")

            key = read_key()
            if key == "q":
                quit_all = True
                break
            if key == "r":
                aborted = True
                break
            if key not in KEY_TO_ACTION:
                continue

            act = int(KEY_TO_ACTION[key])
            obs_buf.append(obs.copy())
            act_buf.append(act)
            obs, _, terminated, truncated, info = env.step(act)

        if quit_all:
            break
        if aborted or not act_buf:
            skipped += 1
            continue

        is_success = bool(info["success"])
        if not is_success:
            failed += 1
        recorded.append(
            DemoEpisode(
                map_id=spec.map_id,
                family_id=spec.family_id,
                difficulty=spec.difficulty.value,
                source="human",
                obs=np.asarray(obs_buf, dtype=np.float16),
                actions=np.asarray(act_buf, dtype=np.int64),
                episode_return=float(info["total_reward"]),
                success=is_success,
                astar_steps=spec.astar_steps,
                metadata={
                    "recorded_seed": args.seed,
                    "termination_reason": info["termination_reason"],
                },
            )
        )
        status = "SUCCESS" if is_success else f"FAILED ({info['termination_reason']})"
        print(f"Recorded {status} in {len(act_buf)} steps (A*: {spec.astar_steps}).")

    verify_demo_leakage(recorded, val_maps, dev_test_maps)
    n_succ = sum(1 for ep in recorded if ep.success)
    save_demos(
        recorded,
        args.output_dir,
        seed=args.seed,
        include_hazard_phase=True,
        extra_metadata={
            "matched_astar_dir": str(args.astar_demo_dir),
            "order_seed": args.seed,
            "n_success": n_succ,
            "n_failed": failed,
            "n_skipped": skipped,
        },
    )
    print(
        f"\nSaved {len(recorded)} human demos ({n_succ} success, {failed} failed, "
        f"{skipped} skipped) to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
