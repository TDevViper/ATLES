"""Tests for space-time A*, deterministic tie-breaking, and hazard phase channels."""

from __future__ import annotations

import numpy as np

from atlas.env import (
    NUM_BASE_CHANNELS,
    NUM_PHASE_CHANNELS,
    CellType,
    Difficulty,
    GridWorldEnv,
    HazardSpec,
    MapSpec,
    TaskConfig,
    generate_map_family,
    solve_expert,
    solve_spacetime_astar,
    solve_static_astar,
)


def test_spacetime_astar_avoids_moving_hazard_where_static_fails() -> None:
    grid = np.full((5, 5), CellType.EMPTY, dtype=np.uint8)
    grid[0, :] = CellType.WALL
    grid[-1, :] = CellType.WALL
    grid[:, 0] = CellType.WALL
    grid[:, -1] = CellType.WALL
    grid[2, 2] = CellType.WALL
    grid[2, 3] = CellType.WALL
    grid[1, 3] = CellType.GOAL
    # Side alcove at (2, 1) lets space-time A* step down out of the way while the hazard passes,
    # whereas static A* walks straight along row 1 and collides head-on at (1, 2).
    hazard = HazardSpec(path=((1, 3), (1, 2), (1, 1)), start_index=0, direction=1)
    spec = MapSpec(
        map_id="st_vs_static",
        family_id="st_fam",
        archetype="unit",
        difficulty=Difficulty.MOVING_HAZARDS,
        grid=grid,
        start=(1, 1),
        goal=(1, 3),
        hazards=(hazard,),
    )

    static_res = solve_static_astar(spec)
    st_res = solve_spacetime_astar(spec)
    assert static_res.solvable is True
    assert st_res.solvable is True
    assert static_res.cost is not None and st_res.cost is not None
    assert st_res.cost > static_res.cost  # must step into alcove or detour

    # Execute static plan: collides with the hazard.
    static_env = GridWorldEnv(spec, task=TaskConfig(max_steps=40))
    static_env.reset(seed=0)
    static_info = {}
    for act in static_res.actions:
        _, _, terminated, truncated, static_info = static_env.step(act)
        if terminated or truncated:
            break
    assert static_info["hit_hazard"] is True

    # Execute space-time plan: succeeds collision-free.
    env = GridWorldEnv(spec, task=TaskConfig(max_steps=40))
    env.reset(seed=0)
    info = {}
    for act in st_res.actions:
        _, _, terminated, truncated, info = env.step(act)
        assert not truncated
        if terminated:
            break
    assert info["success"] is True
    assert info["hit_hazard"] is False


def test_spacetime_astar_solves_generated_moving_hazard_family() -> None:
    maps = generate_map_family(
        difficulty=Difficulty.MOVING_HAZARDS,
        family_id="st_gen_f0",
        split="train",
        family_seed=77,
        variants=4,
        size=10,
    )
    for spec in maps:
        res = solve_expert(spec, avoid_traps=True)
        assert res.solvable is True
        assert res.planner == "spacetime_astar"
        env = GridWorldEnv(spec, task=TaskConfig(max_steps=100))
        env.reset(seed=spec.seed)
        info = {}
        for act in res.actions:
            _, _, terminated, truncated, info = env.step(act)
            if terminated or truncated:
                break
        assert info["success"] is True
        assert info["hit_hazard"] is False


def test_hazard_phase_channels_toggle_and_encode_direction() -> None:
    grid = np.full((5, 5), CellType.EMPTY, dtype=np.uint8)
    grid[0, :] = CellType.WALL
    grid[-1, :] = CellType.WALL
    grid[:, 0] = CellType.WALL
    grid[:, -1] = CellType.WALL
    grid[3, 3] = CellType.GOAL
    hz = HazardSpec(path=((1, 1), (1, 2), (1, 3)), start_index=1, direction=1)
    spec = MapSpec(
        map_id="phase_test",
        family_id="phase_fam",
        archetype="unit",
        difficulty=Difficulty.MOVING_HAZARDS,
        grid=grid,
        start=(3, 1),
        goal=(3, 3),
        hazards=(hz,),
    )

    env_no_phase = GridWorldEnv(spec, include_hazard_phase=False)
    obs9, _ = env_no_phase.reset(seed=0)
    assert obs9.shape == (NUM_BASE_CHANNELS, 5, 5)

    env_phase = GridWorldEnv(spec, include_hazard_phase=True)
    obs11, _ = env_phase.reset(seed=0)
    assert obs11.shape == (NUM_PHASE_CHANNELS, 5, 5)
    # At tick 0, hazard is at (1, 2) moving RIGHT (dc=+1 -> 1.0, dr=0 -> 0.5)
    assert obs11[9, 1, 2] == 0.5
    assert obs11[10, 1, 2] == 1.0
    # After 2 steps (RIGHT -> (1,3), bounce LEFT -> (1,2)), hazard is back at (1,2) moving LEFT!
    obs11, _, _, _, _ = env_phase.step(4)  # wait at (3,1) -> hz at (1,3), next=LEFT
    obs11, _, _, _, _ = env_phase.step(4)  # wait at (3,1) -> hz at (1,2), next=LEFT
    assert obs11[9, 1, 2] == 0.5
    assert obs11[10, 1, 2] == 0.0
