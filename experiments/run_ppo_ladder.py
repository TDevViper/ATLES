"""PPO sanity ladder (Section 5 of spec) using AgentReadoutVIN and sampled evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import pandas as pd

from atlas.env import Difficulty, GridWorldEnv, TaskConfig, load_split
from atlas.rl import build_ppo_model
from atlas.utils import configure_runtime, set_global_seed, start_memory_guard


class DistanceShapingWrapper(gym.Wrapper):
    """Adds a clean potential-based Manhattan distance shaping bonus toward goal."""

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


def _eval_sampled(model, maps: list, task: TaskConfig, n_episodes: int = 20) -> float:
    env = GridWorldEnv(maps=maps, task=task, include_hazard_phase=True)
    succ = 0
    for ep in range(n_episodes):
        idx = ep % len(maps)
        obs, _ = env.reset(seed=5000 + ep, options={"map_index": idx})
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=False)
            obs, _, term, trunc, info = env.step(int(a))
            done = term or trunc
        if info["success"]:
            succ += 1
    return succ / float(n_episodes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ATLAS PPO sanity ladder.")
    parser.add_argument("--split-dir", type=Path, default=Path("data/generated/splits_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/ppo_ladder_v2"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_runtime(cpu_threads=4)
    stop_guard = start_memory_guard(limit_gb=9.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        train = load_split(args.split_dir, "train")
        static_maps = [m for m in train if m.difficulty == Difficulty.STATIC_MAZE]
        task = TaskConfig(max_steps=100)
        set_global_seed(0)

        results = []

        # Step 1: 1 static 10x10 map, shaped reward, 50k steps -> pass >= 95%
        print("=== Step 1: 1 static map, shaped reward, 50k steps ===")
        m1_maps = static_maps[:1]
        env1 = DistanceShapingWrapper(GridWorldEnv(maps=m1_maps, task=task))
        model1 = build_ppo_model(
            env1, arch="agent_vin", channels=32, n_layers=6, features_dim=64,
            seed=0, n_steps=512, batch_size=64, learning_rate=3e-4, ent_coef=0.01, device="cpu",
        )
        model1.learn(total_timesteps=50_000)
        sr1 = _eval_sampled(model1, m1_maps, task, n_episodes=20)
        print(f"Step 1 sampled success: {sr1*100:.1f}% (pass >= 95%)")
        results.append({"step": "1_single_static_shaped", "timesteps": 50_000, "sampled_sr": sr1})

        if sr1 < 0.95:
            print("STOPPING LADDER: Step 1 failed (<95%). Debug PPO setup before continuing.")
            pd.DataFrame(results).to_csv(args.output_dir / "summary.csv", index=False)
            return

        # Step 2: 10 static maps, shaped reward, 100k steps
        print("=== Step 2: 10 static maps, shaped reward, 100k steps ===")
        m10_maps = static_maps[:10]
        env2 = DistanceShapingWrapper(GridWorldEnv(maps=m10_maps, task=task))
        model2 = build_ppo_model(
            env2, arch="agent_vin", channels=32, n_layers=6, features_dim=64,
            seed=0, n_steps=512, batch_size=64, learning_rate=3e-4, ent_coef=0.01, device="cpu",
        )
        model2.learn(total_timesteps=100_000)
        sr2 = _eval_sampled(model2, m10_maps, task, n_episodes=50)
        print(f"Step 2 sampled success: {sr2*100:.1f}%")
        results.append({"step": "2_ten_static_shaped", "timesteps": 100_000, "sampled_sr": sr2})

        # Step 3: 10 static maps, SPARSE reward, 100k steps
        print("=== Step 3: 10 static maps, sparse reward, 100k steps ===")
        env3 = GridWorldEnv(maps=m10_maps, task=task)
        model3 = build_ppo_model(
            env3, arch="agent_vin", channels=32, n_layers=6, features_dim=64,
            seed=0, n_steps=512, batch_size=64, learning_rate=3e-4, ent_coef=0.01, device="cpu",
        )
        model3.learn(total_timesteps=100_000)
        sr3 = _eval_sampled(model3, m10_maps, task, n_episodes=50)
        print(f"Step 3 sampled success: {sr3*100:.1f}%")
        results.append({"step": "3_ten_static_sparse", "timesteps": 100_000, "sampled_sr": sr3})

        # Step 4: Easy-to-hard curriculum across all 4 difficulties (4 x 40k = 160k steps)
        print("=== Step 4: Curriculum (static -> traps -> keys_doors -> all) ===")
        stages = [
            ("static_maze", [m for m in train if m.difficulty == Difficulty.STATIC_MAZE][:20]),
            (
                "traps",
                [m for m in train if m.difficulty in (Difficulty.STATIC_MAZE, Difficulty.TRAPS)][
                    :40
                ],
            ),
            ("keys_doors", [m for m in train if m.difficulty != Difficulty.MOVING_HAZARDS][:60]),
            ("all", train[:80]),
        ]
        # Balance final stage across all 4 diffs
        bal_all = []
        for d in (
            Difficulty.STATIC_MAZE,
            Difficulty.TRAPS,
            Difficulty.KEYS_DOORS,
            Difficulty.MOVING_HAZARDS,
        ):
            bal_all.extend([m for m in train if m.difficulty == d][:20])
        stages[-1] = ("all_balanced", bal_all)

        model4 = None
        curr_curve = []
        for stage_name, stage_maps in stages:
            env_s = DistanceShapingWrapper(GridWorldEnv(maps=stage_maps, task=task))
            if model4 is None:
                model4 = build_ppo_model(
                    env_s,
                    arch="agent_vin",
                    channels=32,
                    n_layers=6,
                    features_dim=64,
                    seed=0,
                    n_steps=512,
                    batch_size=64,
                    learning_rate=3e-4,
                    ent_coef=0.01,
                    device="cpu",
                )
            else:
                model4.set_env(env_s)
            model4.learn(total_timesteps=40_000, reset_num_timesteps=False)
            sr_s = _eval_sampled(model4, bal_all, task, n_episodes=40)
            print(f"  stage={stage_name:14s} | sampled_sr_on_all={sr_s*100:.1f}%")
            curr_curve.append({"stage": stage_name, "sampled_sr_on_all": sr_s})

        results.append(
            {
                "step": "4_curriculum_final",
                "timesteps": 160_000,
                "sampled_sr": curr_curve[-1]["sampled_sr_on_all"],
            }
        )
        pd.DataFrame(results).to_csv(args.output_dir / "summary.csv", index=False)
        pd.DataFrame(curr_curve).to_csv(args.output_dir / "curriculum_curve.csv", index=False)

        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.plot(
            range(len(curr_curve)),
            [c["sampled_sr_on_all"] * 100 for c in curr_curve],
            marker="o",
        )
        ax.set_xticks(range(len(curr_curve)))
        ax.set_xticklabels([c["stage"] for c in curr_curve])
        ax.set_ylabel("Sampled Success on All 4 Difficulties (%)")
        ax.set_ylim(-3, 105)
        ax.set_title("PPO Sanity Ladder Step 4: Curriculum Curve (AgentReadoutVIN)")
        ax.grid(True, linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(args.output_dir / "ppo_curriculum_curve.png", dpi=160)
        plt.close(fig)
    finally:
        stop_guard.set()


if __name__ == "__main__":
    main()
