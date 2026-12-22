"""Shared types and schemas for the ATLAS grid world and downstream modules."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import IntEnum, StrEnum
from typing import Any

import numpy as np


class CellType(IntEnum):
    """Static cell types stored on a map grid."""

    EMPTY = 0
    WALL = 1
    GOAL = 2
    KEY = 3
    DOOR = 4
    TRAP = 5
    HAZARD = 6


class Action(IntEnum):
    """Discrete agent actions."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    INTERACT = 4


ACTION_DELTAS: dict[Action, tuple[int, int]] = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}

ACTION_NAMES: dict[int, str] = {
    Action.UP: "UP",
    Action.DOWN: "DOWN",
    Action.LEFT: "LEFT",
    Action.RIGHT: "RIGHT",
    Action.INTERACT: "INTERACT",
}

CELL_SYMBOLS: dict[int, str] = {
    CellType.EMPTY: ".",
    CellType.WALL: "#",
    CellType.GOAL: "G",
    CellType.KEY: "K",
    CellType.DOOR: "D",
    CellType.TRAP: "T",
    CellType.HAZARD: "H",
}


class Difficulty(StrEnum):
    """Curriculum difficulty tiers from the ATLAS blueprint."""

    STATIC_MAZE = "static_maze"
    KEYS_DOORS = "keys_doors"
    TRAPS = "traps"
    MOVING_HAZARDS = "moving_hazards"
    COMBINED = "combined"


@dataclass(frozen=True)
class TaskConfig:
    """Structured task and reward specification (interface for future NLU module)."""

    ordered_goals: tuple[str, ...] = ("reach_goal",)
    avoid_traps: bool = True
    terminate_on_trap: bool = True
    terminate_on_hazard: bool = True
    step_penalty: float = -0.01
    invalid_action_penalty: float = -0.02
    key_reward: float = 0.25
    door_reward: float = 0.25
    goal_reward: float = 1.0
    trap_penalty: float = -1.0
    hazard_penalty: float = -1.0
    max_steps: int = 100

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ordered_goals"] = list(self.ordered_goals)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskConfig:
        kwargs = dict(data)
        if "ordered_goals" in kwargs:
            kwargs["ordered_goals"] = tuple(kwargs["ordered_goals"])
        return cls(**kwargs)


@dataclass(frozen=True)
class HazardSpec:
    """Deterministic patrol specification for a moving hazard."""

    path: tuple[tuple[int, int], ...]
    start_index: int = 0
    direction: int = 1  # +1 forward along path, -1 backward

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("HazardSpec.path must contain at least one coordinate.")
        if not (0 <= self.start_index < len(self.path)):
            raise ValueError("HazardSpec.start_index out of bounds.")
        if self.direction not in (-1, 1):
            raise ValueError("HazardSpec.direction must be +1 or -1.")

    def position_and_state_after(self, ticks: int) -> tuple[tuple[int, int], int, int]:
        """Return (coord, index, direction) after `ticks` oscillation steps."""
        n = len(self.path)
        if n == 1:
            return self.path[0], 0, 1
        idx = self.start_index
        direction = self.direction
        period = 2 * (n - 1)
        remaining = ticks % period
        for _ in range(remaining):
            nxt = idx + direction
            if nxt < 0 or nxt >= n:
                direction = -direction
                nxt = idx + direction
            idx = nxt
        return self.path[idx], idx, direction

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": [[r, c] for r, c in self.path],
            "start_index": self.start_index,
            "direction": self.direction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HazardSpec:
        return cls(
            path=tuple((int(r), int(c)) for r, c in data["path"]),
            start_index=int(data.get("start_index", 0)),
            direction=int(data.get("direction", 1)),
        )


@dataclass(frozen=True)
class MapSpec:
    """Complete immutable specification of a single grid world map."""

    map_id: str
    family_id: str
    archetype: str
    difficulty: Difficulty
    grid: np.ndarray  # shape (H, W), dtype uint8, values from CellType
    start: tuple[int, int]
    goal: tuple[int, int]
    hazards: tuple[HazardSpec, ...] = ()
    split: str = "unspecified"
    seed: int = 0
    astar_steps: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.grid.ndim != 2:
            raise ValueError(f"Map grid must be 2D, got shape {self.grid.shape}")
        if self.grid.dtype != np.uint8:
            object.__setattr__(self, "grid", self.grid.astype(np.uint8, copy=True))
        else:
            object.__setattr__(self, "grid", self.grid.copy())
        self.grid.setflags(write=False)

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    def wall_hash(self) -> str:
        """Hash of the wall layout alone (useful for checking family separation)."""
        walls = (self.grid == CellType.WALL).astype(np.uint8)
        return hashlib.sha256(walls.tobytes()).hexdigest()[:16]

    def layout_hash(self) -> str:
        """Hash of the complete static layout including start, goal, and hazards."""
        h = hashlib.sha256()
        h.update(self.grid.tobytes())
        h.update(f"{self.start}:{self.goal}:{self.hazards}".encode())
        return h.hexdigest()[:16]

    def to_ascii(self, agent_pos: tuple[int, int] | None = None) -> str:
        """Render the map as an ASCII grid for inspection and debugging."""
        hazard_cells = {hz.path[hz.start_index] for hz in self.hazards}
        lines: list[str] = []
        for r in range(self.height):
            row_chars: list[str] = []
            for c in range(self.width):
                pos = (r, c)
                if agent_pos is not None and pos == agent_pos:
                    row_chars.append("A")
                elif agent_pos is None and pos == self.start:
                    row_chars.append("S")
                elif pos in hazard_cells:
                    row_chars.append("H")
                else:
                    row_chars.append(CELL_SYMBOLS.get(int(self.grid[r, c]), "?"))
            lines.append(" ".join(row_chars))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_id": self.map_id,
            "family_id": self.family_id,
            "archetype": self.archetype,
            "difficulty": self.difficulty.value,
            "grid": self.grid.tolist(),
            "start": [self.start[0], self.start[1]],
            "goal": [self.goal[0], self.goal[1]],
            "hazards": [h.to_dict() for h in self.hazards],
            "split": self.split,
            "seed": self.seed,
            "astar_steps": self.astar_steps,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MapSpec:
        return cls(
            map_id=data["map_id"],
            family_id=data["family_id"],
            archetype=data["archetype"],
            difficulty=Difficulty(data["difficulty"]),
            grid=np.asarray(data["grid"], dtype=np.uint8),
            start=(int(data["start"][0]), int(data["start"][1])),
            goal=(int(data["goal"][0]), int(data["goal"][1])),
            hazards=tuple(HazardSpec.from_dict(h) for h in data.get("hazards", [])),
            split=data.get("split", "unspecified"),
            seed=int(data.get("seed", 0)),
            astar_steps=data.get("astar_steps"),
            metadata=dict(data.get("metadata", {})),
        )
