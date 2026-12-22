"""Uniform random baseline agent."""

from __future__ import annotations

from typing import Any

import numpy as np

from atlas.env.gridworld import GridWorldEnv
from atlas.env.types import Action


class RandomAgent:
    """Selects actions uniformly at random (the performance floor)."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def reset(
        self,
        env: GridWorldEnv,
        obs: np.ndarray,
        info: dict[str, Any],
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, env: GridWorldEnv) -> int:
        return int(self._rng.integers(0, len(Action)))
