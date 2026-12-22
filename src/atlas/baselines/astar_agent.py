"""Classical A* planner baseline agents (static A* and space-time oracle)."""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.env.astar import solve_expert, solve_static_astar
from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import Action


class AStarAgent:
    """Plans an optimal path on episode reset and executes the actions.

    When `use_spacetime=True` (default), dispatches to space-time A* on moving-hazard
    maps and static A* elsewhere. Set `use_spacetime=False` for the static-only baseline.
    """

    def __init__(
        self,
        *,
        avoid_traps: bool = True,
        use_spacetime: bool = True,
        name: str | None = None,
    ) -> None:
        self.avoid_traps = avoid_traps
        self.use_spacetime = use_spacetime
        self.name = name if name is not None else ("astar" if use_spacetime else "static_astar")
        self._plan: tuple[int, ...] = ()
        self._cursor = 0

    def reset(
        self,
        env: GridWorldEnv,
        obs: np.ndarray,
        info: dict[str, Any],
        seed: int | None = None,
    ) -> None:
        if self.use_spacetime:
            result = solve_expert(
                env.current_map,
                avoid_traps=self.avoid_traps,
                start_override=env.agent_pos,
                has_key_start=env.has_key,
                open_doors_mask_start=env.open_doors_mask,
                start_tick=env.steps,
                max_time_steps=env.task.max_steps,
            )
        else:
            result = solve_static_astar(
                env.current_map,
                avoid_traps=self.avoid_traps,
                start_override=env.agent_pos,
                has_key_start=env.has_key,
                open_doors_mask_start=env.open_doors_mask,
            )
        self._plan = result.actions if result.solvable else ()
        self._cursor = 0

    def act(self, obs: np.ndarray, env: GridWorldEnv) -> int:
        if self._cursor < len(self._plan):
            act = self._plan[self._cursor]
            self._cursor += 1
            return act
        return int(Action.INTERACT)
