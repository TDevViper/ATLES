"""Observation-only inference wrappers (raw argmax, sampling, invalid-action mask, anti-loop)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO

from atlas.env.gridworld import (
    CH_AGENT,
    CH_DOOR,
    CH_HAS_KEY,
    CH_HAZARD,
    CH_WALL,
    GridWorldEnv,
)
from atlas.env.types import ACTION_DELTAS, Action

WRAPPER_MODES: tuple[str, ...] = (
    "argmax",
    "sample",
    "argmax+mask",
    "sample+mask",
    "argmax+mask+no_loop",
)


def obs_valid_action_mask(obs: np.ndarray) -> np.ndarray:
    """Compute valid action mask strictly from the observation tensor (no env internals).

    - Masks moves into walls, locked doors, or outside the grid.
    - Allows INTERACT iff (carrying key and adjacent to a locked door) OR any hazard is visible
      in obs[CH_HAZARD] (waiting in place is valid on moving-hazard maps).
    """
    _, h, w = obs.shape
    mask = np.ones(len(Action), dtype=bool)
    agent_coords = np.argwhere(obs[CH_AGENT] > 0.5)
    if len(agent_coords) == 0:
        return mask
    r, c = int(agent_coords[0][0]), int(agent_coords[0][1])

    for act in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
        dr, dc = ACTION_DELTAS[act]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < h and 0 <= nc < w):
            mask[int(act)] = False
        elif obs[CH_WALL, nr, nc] > 0.5 or obs[CH_DOOR, nr, nc] > 0.5:
            mask[int(act)] = False

    has_key = bool(obs[CH_HAS_KEY, 0, 0] > 0.5)
    can_unlock = False
    if has_key:
        for dr, dc in ACTION_DELTAS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and obs[CH_DOOR, nr, nc] > 0.5:
                can_unlock = True
                break
    has_hazard = bool(obs[CH_HAZARD].sum() > 0.5)
    if not can_unlock and not has_hazard:
        mask[int(Action.INTERACT)] = False
    return mask


def _agent_pos_from_obs(obs: np.ndarray) -> tuple[int, int] | None:
    coords = np.argwhere(obs[CH_AGENT] > 0.5)
    if len(coords) == 0:
        return None
    return int(coords[0][0]), int(coords[0][1])


class WrappedPolicyAgent:
    """Evaluates an SB3 PPO policy under one of WRAPPER_MODES using observations only."""

    def __init__(
        self,
        model: PPO,
        mode: str = "argmax",
        *,
        name: str | None = None,
        seed: int = 0,
    ) -> None:
        if mode not in WRAPPER_MODES:
            raise ValueError(f"Unknown mode '{mode}'; choose from {WRAPPER_MODES}")
        self.model = model
        self.mode = mode
        self.name = name if name is not None else mode
        self._rng = np.random.default_rng(seed)
        self._history: list[tuple[int, int]] = []

    def reset(
        self,
        env: GridWorldEnv,
        obs: np.ndarray,
        info: dict[str, Any],
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        pos = _agent_pos_from_obs(obs)
        self._history = [pos] if pos is not None else []

    def act(self, obs: np.ndarray, env: GridWorldEnv) -> int:
        # Never touch `env` — strictly observation-only!
        obs_t = torch.as_tensor(obs[None], dtype=torch.float32)
        with torch.no_grad():
            probs = self.model.policy.get_distribution(obs_t).distribution.probs[0].numpy().copy()

        if "mask" in self.mode:
            mask = obs_valid_action_mask(obs)
            if mask.any():
                probs[~mask] = 0.0

        cur_pos = _agent_pos_from_obs(obs)
        if "no_loop" in self.mode and cur_pos is not None and len(self._history) >= 2:
            prev_pos = self._history[-2]
            r, c = cur_pos
            for act in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
                dr, dc = ACTION_DELTAS[act]
                if (r + dr, c + dc) == prev_pos:
                    alt = probs.copy()
                    alt[int(act)] = 0.0
                    if alt.sum() > 0.01:
                        probs[int(act)] *= 0.01

        total = float(probs.sum())
        if total <= 0.0:
            probs = np.ones(len(Action), dtype=np.float32) / float(len(Action))
        else:
            probs = probs / total

        if "sample" in self.mode:
            chosen = int(self._rng.choice(len(Action), p=probs))
        else:
            chosen = int(np.argmax(probs))

        if cur_pos is not None and chosen in ACTION_DELTAS:
            dr, dc = ACTION_DELTAS[Action(chosen)]
            self._history.append((cur_pos[0] + dr, cur_pos[1] + dc))
        elif cur_pos is not None:
            self._history.append(cur_pos)
        return chosen
