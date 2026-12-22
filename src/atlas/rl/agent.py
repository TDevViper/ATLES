"""Evaluation harness wrapper around any trained SB3 PPO/BC policy."""

from __future__ import annotations

from typing import Any

import numpy as np
from stable_baselines3 import PPO

from atlas.env.gridworld import GridWorldEnv


class PolicyAgent:
    """Wraps an SB3 PPO model (from scratch, BC, or DAgger) as an ATLAS Agent."""

    def __init__(
        self,
        model: PPO,
        *,
        name: str = "policy",
        deterministic: bool = True,
    ) -> None:
        self.model = model
        self.name = name
        self.deterministic = deterministic

    def reset(
        self,
        env: GridWorldEnv,
        obs: np.ndarray,
        info: dict[str, Any],
        seed: int | None = None,
    ) -> None:
        return None

    def act(self, obs: np.ndarray, env: GridWorldEnv) -> int:
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(np.asarray(action).item())
