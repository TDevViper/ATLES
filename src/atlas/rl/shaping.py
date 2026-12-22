"""Reward shaping wrappers for ATLAS reinforcement learning experiments."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import CellType


class DistanceShapingWrapper(gym.Wrapper):
    """Adds potential-based Manhattan distance shaping toward the goal."""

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


class KeyAwareShapingWrapper(gym.Wrapper):
    """Shapes toward the key while locked (uncollected), then toward the goal.

    Resets cleanly when the key disappears (|delta| > 2) to prevent spurious potential spikes.
    """

    def __init__(self, env: GridWorldEnv, coef: float = 0.05) -> None:
        super().__init__(env)
        self.coef = coef
        self._prev_dist = 0

    def _dist(self) -> int:
        u = self.unwrapped
        ar, ac = u.agent_pos
        if not u.has_key:
            keys = np.argwhere(u.grid == CellType.KEY)
            if len(keys) > 0:
                return abs(ar - int(keys[0][0])) + abs(ac - int(keys[0][1]))
        gr, gc = u.current_map.goal
        return abs(ar - gr) + abs(ac - gc)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_dist = self._dist()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        cur_dist = self._dist()
        delta = self._prev_dist - cur_dist
        if abs(delta) > 2:
            delta = 0
        self._prev_dist = cur_dist
        return obs, float(reward) + self.coef * float(delta), terminated, truncated, info
