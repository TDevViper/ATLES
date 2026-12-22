"""Simple hand-coded greedy rule agent (steps toward target, avoids immediate obstacles)."""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import ACTION_DELTAS, Action, CellType


class RuleAgent:
    """Moves greedily toward the key (if a door is locked) or goal, avoiding walls/traps."""

    name = "rule"

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self._recent_positions: list[tuple[int, int]] = []

    def reset(
        self,
        env: GridWorldEnv,
        obs: np.ndarray,
        info: dict[str, Any],
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._recent_positions = [env.agent_pos]

    def _choose_target(self, env: GridWorldEnv) -> tuple[int, int]:
        doors = np.argwhere(env.grid == CellType.DOOR)
        keys = np.argwhere(env.grid == CellType.KEY)
        if len(doors) > 0:
            if not env.has_key and len(keys) > 0:
                return int(keys[0][0]), int(keys[0][1])
            if env.has_key:
                # Target the closest locked door so we can unlock it.
                ar, ac = env.agent_pos
                best = min(
                    ((int(r), int(c)) for r, c in doors),
                    key=lambda p: abs(p[0] - ar) + abs(p[1] - ac),
                )
                return best
        return env.current_map.goal

    def act(self, obs: np.ndarray, env: GridWorldEnv) -> int:
        r, c = env.agent_pos

        # Unlock an adjacent locked door immediately if holding the key.
        if env.has_key:
            for dr, dc in ACTION_DELTAS.values():
                nr, nc = r + dr, c + dc
                if 0 <= nr < env.height and 0 <= nc < env.width:
                    if env.grid[nr, nc] == CellType.DOOR:
                        return int(Action.INTERACT)

        target = self._choose_target(env)
        hazard_set = set(env.hazard_positions)
        recent_set = set(self._recent_positions[-4:])

        candidates: list[tuple[tuple[int, int, float], int]] = []
        for act in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
            dr, dc = ACTION_DELTAS[act]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < env.height and 0 <= nc < env.width):
                continue
            cell = int(env.grid[nr, nc])
            if cell in (CellType.WALL, CellType.DOOR):
                continue
            is_danger = 1 if (cell == CellType.TRAP or (nr, nc) in hazard_set) else 0
            revisited = 1 if (nr, nc) in recent_set else 0
            dist = abs(nr - target[0]) + abs(nc - target[1])
            # Prefer safe cells, unvisited cells, and smaller Manhattan distance to target.
            score = (is_danger, revisited, float(dist) + float(self._rng.uniform(0.0, 1e-4)))
            candidates.append((score, int(act)))

        if not candidates:
            return int(Action.INTERACT)

        candidates.sort(key=lambda item: item[0])
        chosen = candidates[0][1]
        dr, dc = ACTION_DELTAS[Action(chosen)]
        self._recent_positions.append((r + dr, c + dc))
        return chosen
