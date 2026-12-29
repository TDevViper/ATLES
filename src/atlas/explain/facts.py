"""Episode log schema and deterministic fact extraction for Module 7 (Explainer)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from atlas.env.types import ACTION_DELTAS, Action, TaskConfig

# Frozen threshold from PROTOCOL.md (protocol-final-3, selected in-sample on selection set).
FROZEN_ENT_FIRST10_THRESHOLD = 0.2782882208004594


@dataclass(frozen=True)
class EpisodeLog:
    """Raw structured log of one episode (or pre-rollout parse/abstention failure)."""

    map_id: str
    difficulty: str
    termination_reason: (
        str  # goal | trap | hazard | timeout | abstained | invalid_parse | unsolvable
    )
    positions: tuple[tuple[int, int], ...] = ()
    actions: tuple[int, ...] = ()
    steps: int = 0
    collected_key: bool = False
    opened_door: bool = False
    hit_trap: bool = False
    hit_hazard: bool = False
    map_has_key: bool = False
    map_has_door: bool = False
    door_positions: tuple[tuple[int, int], ...] = ()
    flagged_cells: tuple[tuple[int, int], ...] = ()
    invalid_action_count: int = 0
    abstained: bool = False
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def count_motion_events(
    positions: tuple[tuple[int, int], ...],
    actions: tuple[int, ...],
    door_positions: tuple[tuple[int, int], ...] = (),
) -> dict[str, Any]:
    """Derive revisit, backtrack, bump, and near-door backtrack counts from raw trace."""
    if not positions:
        return {
            "max_cell_visits": 0,
            "most_visited_cell": None,
            "revisit_count": 0,
            "backtrack_count": 0,
            "bump_count": 0,
            "near_door_backtracks": 0,
        }

    visit_counts = Counter(positions)
    # Deterministic tie-break: highest count, then earliest appearance order.
    best_cell: tuple[int, int] | None = None
    best_count = 0
    for pos in positions:
        cnt = visit_counts[pos]
        if cnt > best_count:
            best_count = cnt
            best_cell = pos
    revisit_count = sum(max(0, c - 1) for c in visit_counts.values())

    bump_count = 0
    backtrack_count = 0
    near_door_backtracks = 0
    door_set = set(door_positions)
    n_steps = min(len(actions), max(0, len(positions) - 1))
    for t in range(n_steps):
        cur = positions[t]
        nxt = positions[t + 1]
        act = int(actions[t])
        if act in ACTION_DELTAS and nxt == cur:
            bump_count += 1
        elif t >= 1 and nxt == positions[t - 1] and nxt != cur:
            backtrack_count += 1
            if door_set and any(
                _manhattan(cur, dp) <= 1 or _manhattan(nxt, dp) <= 1 for dp in door_set
            ):
                near_door_backtracks += 1

    return {
        "max_cell_visits": int(best_count),
        "most_visited_cell": best_cell,
        "revisit_count": int(revisit_count),
        "backtrack_count": int(backtrack_count),
        "bump_count": int(bump_count),
        "near_door_backtracks": int(near_door_backtracks),
    }


def classify_failure(
    *,
    termination_reason: str,
    abstained: bool,
    flagged_cells_count: int,
    astar_solvable: bool | None,
    map_has_door: bool,
    opened_door: bool,
    motion: dict[str, Any],
    invalid_action_count: int,
) -> tuple[str, bool]:
    """Return (failure_category, cause_known) strictly from observed log fields."""
    if termination_reason == "invalid_parse" or flagged_cells_count > 0:
        return "invalid_parse", True
    if termination_reason == "unsolvable" or astar_solvable is False:
        return "unsolvable", True
    if abstained or termination_reason == "abstained":
        return "abstained", True
    if termination_reason == "goal":
        return "success", True
    if termination_reason == "trap":
        return "trap_hit", True
    if termination_reason == "hazard":
        return "hazard_hit", True
    if termination_reason == "timeout":
        if map_has_door and not opened_door and motion["near_door_backtracks"] >= 2:
            return "timeout_stuck_near_door", True
        if (
            max(motion["bump_count"], invalid_action_count) >= 3
            and motion["bump_count"] >= motion["backtrack_count"]
        ):
            return "timeout_wall_or_invalid", True
        if motion["max_cell_visits"] >= 3 or motion["backtrack_count"] >= 3:
            return "timeout_loop", True
        return "timeout_unknown", False
    return "unknown_outcome", False


def extract_episode_facts(
    log: EpisodeLog,
    *,
    astar_solvable: bool | None = None,
    astar_steps: int | None = None,
    ent_first10: float | None = None,
    ent_first10_threshold: float | None = None,
    task_config: TaskConfig | None = None,
) -> dict[str, Any]:
    """Extract a flat dictionary of named, raw-log-derived facts."""
    motion = count_motion_events(log.positions, log.actions, log.door_positions)
    steps = int(log.steps if log.steps > 0 or not log.actions else len(log.actions))
    flagged_count = len(log.flagged_cells)
    outcome = (
        "invalid_parse"
        if log.termination_reason == "invalid_parse" or flagged_count > 0
        else (
            "unsolvable"
            if log.termination_reason == "unsolvable" or astar_solvable is False
            else ("abstained" if log.abstained else log.termination_reason)
        )
    )
    failure_category, cause_known = classify_failure(
        termination_reason=outcome,
        abstained=(log.abstained or outcome == "abstained"),
        flagged_cells_count=flagged_count,
        astar_solvable=astar_solvable,
        map_has_door=log.map_has_door,
        opened_door=log.opened_door,
        motion=motion,
        invalid_action_count=log.invalid_action_count,
    )
    path_ratio: float | None = None
    if astar_steps is not None and astar_steps > 0 and steps > 0:
        path_ratio = float(steps) / float(astar_steps)

    return {
        "map_id": log.map_id,
        "difficulty": log.difficulty,
        "outcome": outcome,
        "failure_category": failure_category,
        "cause_known": cause_known,
        "steps": steps,
        "max_steps": int(task_config.max_steps) if task_config is not None else None,
        "final_pos": log.positions[-1] if log.positions else None,
        "astar_solvable": astar_solvable,
        "astar_steps": int(astar_steps) if astar_steps is not None else None,
        "path_length_ratio": path_ratio,
        "max_cell_visits": motion["max_cell_visits"],
        "most_visited_cell": motion["most_visited_cell"],
        "revisit_count": motion["revisit_count"],
        "backtrack_count": motion["backtrack_count"],
        "bump_count": motion["bump_count"],
        "near_door_backtracks": motion["near_door_backtracks"],
        "invalid_action_count": int(log.invalid_action_count),
        "map_has_key": bool(log.map_has_key),
        "map_has_door": bool(log.map_has_door),
        "collected_key": bool(log.collected_key),
        "opened_door": bool(log.opened_door),
        "hit_trap": bool(log.hit_trap),
        "hit_hazard": bool(log.hit_hazard),
        "flagged_cells_count": int(flagged_count),
        "ent_first10": float(ent_first10) if ent_first10 is not None else None,
        "ent_first10_threshold": (
            float(ent_first10_threshold) if ent_first10_threshold is not None else None
        ),
        "abstained": bool(log.abstained or outcome == "abstained"),
        "task_ordered_goals": (
            tuple(task_config.ordered_goals) if task_config is not None else None
        ),
        "avoid_traps": bool(task_config.avoid_traps) if task_config is not None else None,
        "interact_count": int(sum(1 for a in log.actions if int(a) == int(Action.INTERACT))),
    }
