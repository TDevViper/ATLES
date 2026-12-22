"""Unit tests for the exact state-space A* planner."""

from __future__ import annotations

import numpy as np

from atlas.env import Action, CellType, Difficulty, GridWorldEnv, MapSpec, TaskConfig, solve_astar


def _make_map(rows: list[str], difficulty: Difficulty = Difficulty.STATIC_MAZE) -> MapSpec:
    char_map = {
        ".": CellType.EMPTY,
        "#": CellType.WALL,
        "G": CellType.GOAL,
        "K": CellType.KEY,
        "D": CellType.DOOR,
        "T": CellType.TRAP,
    }
    h = len(rows)
    w = len(rows[0])
    grid = np.zeros((h, w), dtype=np.uint8)
    start = (1, 1)
    goal = (1, 1)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch == "S":
                start = (r, c)
                grid[r, c] = CellType.EMPTY
            elif ch == "G":
                goal = (r, c)
                grid[r, c] = CellType.GOAL
            else:
                grid[r, c] = char_map[ch]
    return MapSpec(
        map_id="test_map",
        family_id="test_fam",
        archetype="unit",
        difficulty=difficulty,
        grid=grid,
        start=start,
        goal=goal,
    )


def test_astar_static_shortest_path() -> None:
    spec = _make_map(
        [
            "######",
            "#S.#G#",
            "#..#.#",
            "#....#",
            "######",
        ]
    )
    res = solve_astar(spec)
    assert res.solvable is True
    assert res.cost == 7  # S(1,1)->(2,1)->(3,1)->(3,2)->(3,3)->(3,4)->(2,4)->G(1,4)
    assert res.requires_key is False


def test_astar_unsolvable_map() -> None:
    spec = _make_map(
        [
            "#####",
            "#S#G#",
            "#####",
        ]
    )
    res = solve_astar(spec)
    assert res.solvable is False
    assert res.cost is None


def test_astar_key_and_door_executes_in_env() -> None:
    spec = _make_map(
        [
            "#######",
            "#S.#.G#",
            "#..D..#",
            "#K.#..#",
            "#######",
        ],
        difficulty=Difficulty.KEYS_DOORS,
    )
    res = solve_astar(spec)
    assert res.solvable is True
    assert res.requires_key is True
    assert int(Action.INTERACT) in res.actions

    env = GridWorldEnv(spec, task=TaskConfig(max_steps=50))
    env.reset(seed=0)
    terminated = False
    info = {}
    for act in res.actions:
        _, _, terminated, truncated, info = env.step(act)
        assert not truncated
    assert terminated is True
    assert info["success"] is True
    assert info["collected_key"] is True
    assert info["opened_door"] is True
    assert info["steps"] == res.cost


def test_astar_avoids_traps_when_requested() -> None:
    spec = _make_map(
        [
            "#######",
            "#S.T.G#",
            "#.....#",
            "#######",
        ],
        difficulty=Difficulty.TRAPS,
    )
    safe = solve_astar(spec, avoid_traps=True)
    unsafe = solve_astar(spec, avoid_traps=False)
    assert safe.solvable is True
    assert unsafe.solvable is True
    assert safe.cost is not None and unsafe.cost is not None
    assert safe.cost > unsafe.cost  # detour around trap is longer than going straight
    assert (1, 3) not in safe.path
