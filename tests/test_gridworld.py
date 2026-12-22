"""Unit tests for the Gymnasium GridWorldEnv."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from atlas.env import (
    NUM_OBS_CHANNELS,
    Action,
    CellType,
    Difficulty,
    GridWorldEnv,
    HazardSpec,
    MapSpec,
    TaskConfig,
    generate_map_family,
)


def test_gymnasium_check_env_passes() -> None:
    maps = generate_map_family(
        difficulty=Difficulty.STATIC_MAZE,
        family_id="check_env_f0",
        split="train",
        family_seed=10,
        variants=2,
        size=10,
    )
    env = GridWorldEnv(maps=maps)
    check_env(env, skip_render_check=True)


def test_observation_shape_and_scaling_16x16() -> None:
    maps = generate_map_family(
        difficulty=Difficulty.TRAPS,
        family_id="scale_16",
        split="train",
        family_seed=55,
        variants=1,
        size=16,
    )
    env = GridWorldEnv(maps=maps)
    obs, info = env.reset(seed=0)
    assert obs.shape == (NUM_OBS_CHANNELS, 16, 16)
    assert obs.dtype == np.float32
    assert np.all((obs >= 0.0) & (obs <= 1.0))
    assert info["agent_pos"] == maps[0].start


def test_moving_hazard_patrol_and_collision() -> None:
    grid = np.full((5, 5), CellType.EMPTY, dtype=np.uint8)
    grid[0, :] = CellType.WALL
    grid[-1, :] = CellType.WALL
    grid[:, 0] = CellType.WALL
    grid[:, -1] = CellType.WALL
    grid[3, 3] = CellType.GOAL

    hazard = HazardSpec(path=((1, 3), (1, 2), (1, 1)), start_index=0, direction=1)
    spec = MapSpec(
        map_id="hz_test",
        family_id="hz_fam",
        archetype="unit",
        difficulty=Difficulty.MOVING_HAZARDS,
        grid=grid,
        start=(1, 1),
        goal=(3, 3),
        hazards=(hazard,),
    )
    env = GridWorldEnv(spec, task=TaskConfig(terminate_on_hazard=True))
    env.reset(seed=0)

    # Agent moves RIGHT to (1, 2); hazard moves from (1, 3) to (1, 2) -> collision!
    _, reward, terminated, truncated, info = env.step(int(Action.RIGHT))
    assert terminated is True
    assert truncated is False
    assert info["hit_hazard"] is True
    assert info["termination_reason"] == "hazard"
    assert reward < 0


def test_trap_terminates_with_penalty() -> None:
    grid = np.full((5, 5), CellType.EMPTY, dtype=np.uint8)
    grid[0, :] = CellType.WALL
    grid[-1, :] = CellType.WALL
    grid[:, 0] = CellType.WALL
    grid[:, -1] = CellType.WALL
    grid[1, 2] = CellType.TRAP
    grid[3, 3] = CellType.GOAL

    spec = MapSpec(
        map_id="trap_test",
        family_id="trap_fam",
        archetype="unit",
        difficulty=Difficulty.TRAPS,
        grid=grid,
        start=(1, 1),
        goal=(3, 3),
    )
    env = GridWorldEnv(spec, task=TaskConfig(terminate_on_trap=True))
    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(int(Action.RIGHT))
    assert terminated is True
    assert info["hit_trap"] is True
    assert info["termination_reason"] == "trap"
    assert reward < -0.5


def test_ansi_render_and_timeout() -> None:
    grid = np.full((5, 5), CellType.EMPTY, dtype=np.uint8)
    grid[0, :] = CellType.WALL
    grid[-1, :] = CellType.WALL
    grid[:, 0] = CellType.WALL
    grid[:, -1] = CellType.WALL
    grid[3, 3] = CellType.GOAL
    spec = MapSpec(
        map_id="render_test",
        family_id="render_fam",
        archetype="unit",
        difficulty=Difficulty.STATIC_MAZE,
        grid=grid,
        start=(1, 1),
        goal=(3, 3),
    )
    env = GridWorldEnv(spec, task=TaskConfig(max_steps=3), render_mode="ansi")
    env.reset(seed=0)
    rendered = env.render()
    assert rendered is not None and "A" in rendered and "G" in rendered
    for _ in range(3):
        _, _, terminated, truncated, info = env.step(int(Action.UP))  # bump wall
    assert terminated is False
    assert truncated is True
    assert info["termination_reason"] == "timeout"
