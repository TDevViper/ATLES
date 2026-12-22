"""Protocol interface shared by baseline and learned agents."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from atlas.env.gridworld import GridWorldEnv


class Agent(Protocol):
    """Minimal agent contract accepted by the ATLAS evaluation harness."""

    name: str

    def reset(
        self,
        env: GridWorldEnv,
        obs: np.ndarray,
        info: dict[str, Any],
        seed: int | None = None,
    ) -> None:
        """Reset internal agent state at the start of an episode."""
        ...

    def act(self, obs: np.ndarray, env: GridWorldEnv) -> int:
        """Choose a discrete action given the current observation and environment."""
        ...
