"""Gymnasium grid world environment for ATLAS (10x10 up to 16x16)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from atlas.env.types import (
    ACTION_DELTAS,
    Action,
    CellType,
    MapSpec,
    TaskConfig,
)

# Observation channels (channel-first: (C, H, W))
CH_EMPTY = 0
CH_WALL = 1
CH_GOAL = 2
CH_KEY = 3
CH_DOOR = 4
CH_TRAP = 5
CH_HAZARD = 6
CH_AGENT = 7
CH_HAS_KEY = 8
# Optional hazard motion phase/direction channels (next step delta mapped to [0, 1])
CH_HAZARD_DR = 9
CH_HAZARD_DC = 10

NUM_BASE_CHANNELS = 9
NUM_PHASE_CHANNELS = 11
NUM_OBS_CHANNELS = NUM_PHASE_CHANNELS


class GridWorldEnv(gym.Env[np.ndarray, int]):
    """Configurable multi-channel grid world supporting keys, doors, traps, and moving hazards.

    Set `include_hazard_phase=True` (default, 11 channels) so moving-hazard velocity/direction
    is fully observable for Markov policies and behavior cloning.
    Set `include_hazard_phase=False` (9 channels) for observation ablations (Experiment E6).
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 8}

    def __init__(
        self,
        maps: MapSpec | Sequence[MapSpec],
        task: TaskConfig | None = None,
        *,
        render_mode: str | None = None,
        cycle_maps: bool = False,
        include_hazard_phase: bool = True,
        obs_dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
    ) -> None:
        super().__init__()
        if isinstance(maps, MapSpec):
            self.maps: list[MapSpec] = [maps]
        else:
            if not maps:
                raise ValueError("GridWorldEnv requires at least one MapSpec.")
            self.maps = list(maps)

        heights = {m.height for m in self.maps}
        widths = {m.width for m in self.maps}
        if len(heights) != 1 or len(widths) != 1:
            raise ValueError("All maps passed to a single GridWorldEnv must share (H, W).")

        self.height = next(iter(heights))
        self.width = next(iter(widths))
        self.task = task if task is not None else TaskConfig()
        self.render_mode = render_mode
        self.cycle_maps = cycle_maps
        self.include_hazard_phase = include_hazard_phase
        self._obs_dtype = np.dtype(obs_dtype)
        self._map_cursor = 0

        self.num_channels = NUM_PHASE_CHANNELS if include_hazard_phase else NUM_BASE_CHANNELS
        self.action_space = spaces.Discrete(len(Action))
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_channels, self.height, self.width),
            dtype=self._obs_dtype,
        )

        # Episode state (populated on reset)
        self.current_map: MapSpec = self.maps[0]
        self.grid: np.ndarray = self.current_map.grid.copy()
        self.agent_pos: tuple[int, int] = self.current_map.start
        self.has_key: bool = False
        self.steps: int = 0
        self.total_reward: float = 0.0
        self.hit_trap: bool = False
        self.hit_hazard: bool = False
        self.collected_key: bool = False
        self.opened_door: bool = False
        self.trajectory: list[tuple[int, int]] = []
        self._hazard_positions: list[tuple[int, int]] = []
        self._hazard_indices: list[int] = []
        self._hazard_dirs: list[int] = []

    @property
    def hazard_positions(self) -> tuple[tuple[int, int], ...]:
        """Current positions of all moving hazards."""
        return tuple(self._hazard_positions)

    @property
    def open_doors_mask(self) -> int:
        """Bitmask of currently unlocked doors matching A*'s door indexing."""
        mask = 0
        bit_idx = 0
        orig = self.current_map.grid
        for r in range(self.height):
            for c in range(self.width):
                if orig[r, c] == CellType.DOOR:
                    if self.grid[r, c] != CellType.DOOR:
                        mask |= 1 << bit_idx
                    bit_idx += 1
        return mask

    def _next_hazard_delta(self, hz_idx: int) -> tuple[int, int]:
        """Return (dr, dc) that hazard `hz_idx` will move on the next tick."""
        hz = self.current_map.hazards[hz_idx]
        n = len(hz.path)
        if n <= 1:
            return (0, 0)
        idx = self._hazard_indices[hz_idx]
        direction = self._hazard_dirs[hz_idx]
        nxt = idx + direction
        if nxt < 0 or nxt >= n:
            direction = -direction
            nxt = idx + direction
        cur_r, cur_c = hz.path[idx]
        nxt_r, nxt_c = hz.path[nxt]
        return (nxt_r - cur_r, nxt_c - cur_c)

    def _select_map(self, options: dict[str, Any] | None) -> MapSpec:
        if options and "map_spec" in options:
            spec = options["map_spec"]
            if not isinstance(spec, MapSpec):
                raise TypeError("options['map_spec'] must be a MapSpec instance.")
            return spec
        if options and "map_index" in options:
            return self.maps[int(options["map_index"])]
        if self.cycle_maps:
            spec = self.maps[self._map_cursor % len(self.maps)]
            self._map_cursor += 1
            return spec
        if len(self.maps) == 1:
            return self.maps[0]
        idx = int(self.np_random.integers(0, len(self.maps)))
        return self.maps[idx]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.current_map = self._select_map(options)
        self.grid = self.current_map.grid.copy()
        self.agent_pos = self.current_map.start
        self.has_key = False
        self.steps = 0
        self.total_reward = 0.0
        self.hit_trap = False
        self.hit_hazard = False
        self.collected_key = False
        self.opened_door = False
        self.trajectory = [self.agent_pos]

        self._hazard_positions = [hz.path[hz.start_index] for hz in self.current_map.hazards]
        self._hazard_indices = [hz.start_index for hz in self.current_map.hazards]
        self._hazard_dirs = [hz.direction for hz in self.current_map.hazards]

        if self.grid[self.agent_pos] == CellType.KEY:
            self.grid[self.agent_pos] = CellType.EMPTY
            self.has_key = True
            self.collected_key = True

        obs = self._build_obs()
        info = self._build_info(termination_reason="running")
        return obs, info

    def _advance_hazards(self) -> list[tuple[int, int]]:
        prev_positions = list(self._hazard_positions)
        for i, hz in enumerate(self.current_map.hazards):
            n = len(hz.path)
            if n <= 1:
                continue
            idx = self._hazard_indices[i]
            direction = self._hazard_dirs[i]
            nxt = idx + direction
            if nxt < 0 or nxt >= n:
                direction = -direction
                nxt = idx + direction
            self._hazard_indices[i] = nxt
            self._hazard_dirs[i] = direction
            self._hazard_positions[i] = hz.path[nxt]
        return prev_positions

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = int(action)
        if not self.action_space.contains(act):
            raise ValueError(f"Invalid action {action}; expected 0..{len(Action) - 1}")

        self.steps += 1
        reward = self.task.step_penalty
        terminated = False
        truncated = False
        termination_reason = "running"

        prev_agent_pos = self.agent_pos
        r, c = self.agent_pos
        valid_action = True

        if act in ACTION_DELTAS:
            dr, dc = ACTION_DELTAS[Action(act)]
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.height and 0 <= nc < self.width:
                cell = int(self.grid[nr, nc])
                if cell in (CellType.WALL, CellType.DOOR):
                    valid_action = False
                else:
                    self.agent_pos = (nr, nc)
                    if cell == CellType.KEY:
                        self.grid[nr, nc] = CellType.EMPTY
                        self.has_key = True
                        self.collected_key = True
                        reward += self.task.key_reward
                    elif cell == CellType.TRAP:
                        self.hit_trap = True
                        reward += self.task.trap_penalty
                        if self.task.terminate_on_trap:
                            terminated = True
                            termination_reason = "trap"
                    elif cell == CellType.GOAL:
                        reward += self.task.goal_reward
                        terminated = True
                        termination_reason = "goal"
            else:
                valid_action = False
        else:
            unlocked_any = False
            if self.has_key:
                for dr, dc in ACTION_DELTAS.values():
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.height and 0 <= nc < self.width:
                        if self.grid[nr, nc] == CellType.DOOR:
                            self.grid[nr, nc] = CellType.EMPTY
                            unlocked_any = True
            if unlocked_any:
                self.opened_door = True
                reward += self.task.door_reward
            else:
                valid_action = False

        if not valid_action:
            reward += self.task.invalid_action_penalty

        if not terminated and self.current_map.hazards:
            prev_hazards = self._advance_hazards()
            for old_h, new_h in zip(prev_hazards, self._hazard_positions, strict=True):
                same_cell = new_h == self.agent_pos
                head_on_swap = old_h == self.agent_pos and new_h == prev_agent_pos
                if same_cell or head_on_swap:
                    self.hit_hazard = True
                    reward += self.task.hazard_penalty
                    if self.task.terminate_on_hazard:
                        terminated = True
                        termination_reason = "hazard"
                    break

        if not terminated and self.steps >= self.task.max_steps:
            truncated = True
            termination_reason = "timeout"

        self.trajectory.append(self.agent_pos)
        self.total_reward += reward

        obs = self._build_obs()
        info = self._build_info(termination_reason=termination_reason)
        return obs, float(reward), terminated, truncated, info

    def _build_obs(self) -> np.ndarray:
        obs = np.zeros((self.num_channels, self.height, self.width), dtype=self._obs_dtype)
        obs[CH_EMPTY] = (self.grid == CellType.EMPTY).astype(self._obs_dtype)
        obs[CH_WALL] = (self.grid == CellType.WALL).astype(self._obs_dtype)
        obs[CH_GOAL] = (self.grid == CellType.GOAL).astype(self._obs_dtype)
        obs[CH_KEY] = (self.grid == CellType.KEY).astype(self._obs_dtype)
        obs[CH_DOOR] = (self.grid == CellType.DOOR).astype(self._obs_dtype)
        obs[CH_TRAP] = (self.grid == CellType.TRAP).astype(self._obs_dtype)
        if self.include_hazard_phase:
            obs[CH_HAZARD_DR] = 0.5
            obs[CH_HAZARD_DC] = 0.5
        for i, (hr, hc) in enumerate(self._hazard_positions):
            obs[CH_HAZARD, hr, hc] = 1
            if self.include_hazard_phase:
                dr, dc = self._next_hazard_delta(i)
                obs[CH_HAZARD_DR, hr, hc] = 0.5 + 0.5 * float(dr)
                obs[CH_HAZARD_DC, hr, hc] = 0.5 + 0.5 * float(dc)
        ar, ac = self.agent_pos
        obs[CH_AGENT, ar, ac] = 1
        if self.has_key:
            obs[CH_HAS_KEY] = 1
        return obs

    def _build_info(self, termination_reason: str) -> dict[str, Any]:
        return {
            "map_id": self.current_map.map_id,
            "family_id": self.current_map.family_id,
            "difficulty": self.current_map.difficulty.value,
            "split": self.current_map.split,
            "steps": self.steps,
            "astar_steps": self.current_map.astar_steps,
            "total_reward": self.total_reward,
            "success": termination_reason == "goal",
            "termination_reason": termination_reason,
            "has_key": self.has_key,
            "open_doors_mask": self.open_doors_mask,
            "collected_key": self.collected_key,
            "opened_door": self.opened_door,
            "hit_trap": self.hit_trap,
            "hit_hazard": self.hit_hazard,
            "agent_pos": self.agent_pos,
            "hazard_positions": tuple(self._hazard_positions),
        }

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        hazard_set = set(self._hazard_positions)
        lines: list[str] = []
        for r in range(self.height):
            row: list[str] = []
            for c in range(self.width):
                pos = (r, c)
                if pos == self.agent_pos:
                    row.append("A")
                elif pos in hazard_set:
                    row.append("H")
                else:
                    cell = int(self.grid[r, c])
                    symbol = {
                        CellType.EMPTY: ".",
                        CellType.WALL: "#",
                        CellType.GOAL: "G",
                        CellType.KEY: "K",
                        CellType.DOOR: "D",
                        CellType.TRAP: "T",
                    }.get(cell, "?")
                    row.append(symbol)
            lines.append(" ".join(row))
        return "\n".join(lines)
