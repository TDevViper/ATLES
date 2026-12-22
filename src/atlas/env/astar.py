"""Exact static and space-time A* planners for ATLAS grid worlds."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from atlas.env.types import ACTION_DELTAS, Action, CellType, HazardSpec, MapSpec

# Fixed deterministic action expansion order (Section 4.2 of Stage Guide).
# Consistent tie-breaking ensures the oracle is a deterministic function of state.
DETERMINISTIC_MOVE_ORDER: tuple[Action, ...] = (
    Action.UP,
    Action.RIGHT,
    Action.DOWN,
    Action.LEFT,
)


@dataclass(frozen=True)
class AStarResult:
    """Result returned by an A* planner."""

    solvable: bool
    actions: tuple[int, ...] = ()
    path: tuple[tuple[int, int], ...] = ()
    cost: int | None = None
    nodes_expanded: int = 0
    requires_key: bool = False
    planner: str = "static_astar"


def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def hazard_period(hazards: tuple[HazardSpec, ...]) -> int:
    """Return the least common multiple of all oscillating hazard periods (minimum 1)."""
    period = 1
    for hz in hazards:
        n = len(hz.path)
        if n > 1:
            period = math.lcm(period, 2 * (n - 1))
    return period


def _hazard_positions_at_tick(
    hazards: tuple[HazardSpec, ...],
    tick: int,
) -> tuple[tuple[int, int], ...]:
    return tuple(hz.position_and_state_after(tick)[0] for hz in hazards)


def _extract_keys_and_doors(
    map_spec: MapSpec,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int], set[tuple[int, int]]]:
    grid = map_spec.grid
    height, width = grid.shape
    door_positions: list[tuple[int, int]] = []
    door_bit: dict[tuple[int, int], int] = {}
    key_positions: set[tuple[int, int]] = set()
    for r in range(height):
        for c in range(width):
            cell = int(grid[r, c])
            if cell == CellType.DOOR:
                door_bit[(r, c)] = 1 << len(door_positions)
                door_positions.append((r, c))
            elif cell == CellType.KEY:
                key_positions.add((r, c))
    return door_positions, door_bit, key_positions


def _reconstruct_plan(
    goal_state: tuple,
    came_from: dict[tuple, tuple[tuple, int]],
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    actions_rev: list[int] = []
    path_rev: list[tuple[int, int]] = [(int(goal_state[0]), int(goal_state[1]))]
    cur = goal_state
    while cur in came_from:
        prev_state, act = came_from[cur]
        actions_rev.append(act)
        path_rev.append((int(prev_state[0]), int(prev_state[1])))
        cur = prev_state
    actions_rev.reverse()
    path_rev.reverse()
    return tuple(actions_rev), tuple(path_rev)


def solve_static_astar(
    map_spec: MapSpec,
    *,
    avoid_traps: bool = True,
    trap_cost: int = 1,
    start_override: tuple[int, int] | None = None,
    has_key_start: bool = False,
    open_doors_mask_start: int = 0,
    max_expansions: int = 50_000,
) -> AStarResult:
    """Find an optimal static action sequence ignoring moving hazards.

    State space: (row, col, has_key, open_doors_bitmask).
    Uses fixed deterministic tie-breaking order: UP, RIGHT, DOWN, LEFT, INTERACT.
    """
    grid = map_spec.grid
    height, width = grid.shape
    start = start_override if start_override is not None else map_spec.start
    goal = map_spec.goal

    door_positions, door_bit, key_positions = _extract_keys_and_doors(map_spec)
    if start in key_positions:
        has_key_start = True

    start_state = (start[0], start[1], bool(has_key_start), int(open_doors_mask_start))

    tie = 0
    frontier: list[tuple[int, int, int, tuple[int, int, bool, int]]] = []
    heapq.heappush(frontier, (_manhattan(start, goal), 0, tie, start_state))

    g_scores: dict[tuple[int, int, bool, int], int] = {start_state: 0}
    came_from: dict[tuple[int, int, bool, int], tuple[tuple[int, int, bool, int], int]] = {}
    nodes_expanded = 0

    while frontier and nodes_expanded < max_expansions:
        _, g, _, state = heapq.heappop(frontier)
        if g > g_scores.get(state, 10**9):
            continue

        r, c, has_key, open_mask = state
        nodes_expanded += 1

        if (r, c) == goal:
            actions, path = _reconstruct_plan(state, came_from)
            return AStarResult(
                solvable=True,
                actions=actions,
                path=path,
                cost=g,
                nodes_expanded=nodes_expanded,
                requires_key=(open_mask != 0),
                planner="static_astar",
            )

        for act in DETERMINISTIC_MOVE_ORDER:
            dr, dc = ACTION_DELTAS[act]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue
            cell = int(grid[nr, nc])
            if cell == CellType.WALL:
                continue
            if cell == CellType.DOOR and not (open_mask & door_bit[(nr, nc)]):
                continue
            step_cost = 1
            if cell == CellType.TRAP:
                if avoid_traps:
                    continue
                step_cost = trap_cost

            next_has_key = has_key or ((nr, nc) in key_positions)
            next_state = (nr, nc, next_has_key, open_mask)
            next_g = g + step_cost
            if next_g < g_scores.get(next_state, 10**9):
                g_scores[next_state] = next_g
                came_from[next_state] = (state, int(act))
                tie += 1
                h = _manhattan((nr, nc), goal)
                heapq.heappush(frontier, (next_g + h, next_g, tie, next_state))

        if has_key and door_positions:
            new_mask = open_mask
            for act in DETERMINISTIC_MOVE_ORDER:
                dr, dc = ACTION_DELTAS[act]
                bit = door_bit.get((r + dr, c + dc))
                if bit is not None and not (new_mask & bit):
                    new_mask |= bit
            if new_mask != open_mask:
                next_state = (r, c, has_key, new_mask)
                next_g = g + 1
                if next_g < g_scores.get(next_state, 10**9):
                    g_scores[next_state] = next_g
                    came_from[next_state] = (state, int(Action.INTERACT))
                    tie += 1
                    h = _manhattan((r, c), goal)
                    heapq.heappush(frontier, (next_g + h, next_g, tie, next_state))

    return AStarResult(solvable=False, nodes_expanded=nodes_expanded, planner="static_astar")


def solve_spacetime_astar(
    map_spec: MapSpec,
    *,
    avoid_traps: bool = True,
    trap_cost: int = 1,
    start_override: tuple[int, int] | None = None,
    has_key_start: bool = False,
    open_doors_mask_start: int = 0,
    start_tick: int = 0,
    max_expansions: int = 100_000,
    max_time_steps: int = 100,
) -> AStarResult:
    """Find an optimal collision-free action sequence accounting for moving hazards.

    State space: (row, col, has_key, open_doors_bitmask, tick_mod_period).
    Collision checks match GridWorldEnv exactly:
      - Reaching the goal ends the episode immediately (before hazards advance).
      - Otherwise, after hazards advance from t -> t+1, colliding on the same cell
        or swapping head-on with a hazard is forbidden.
      - INTERACT when not adjacent to a locked door acts as a deterministic wait-in-place.
    """
    if not map_spec.hazards:
        return solve_static_astar(
            map_spec,
            avoid_traps=avoid_traps,
            trap_cost=trap_cost,
            start_override=start_override,
            has_key_start=has_key_start,
            open_doors_mask_start=open_doors_mask_start,
            max_expansions=max_expansions,
        )

    grid = map_spec.grid
    height, width = grid.shape
    start = start_override if start_override is not None else map_spec.start
    goal = map_spec.goal
    period = hazard_period(map_spec.hazards)

    hz_at: list[tuple[tuple[int, int], ...]] = [
        _hazard_positions_at_tick(map_spec.hazards, t) for t in range(period)
    ]

    door_positions, door_bit, key_positions = _extract_keys_and_doors(map_spec)
    if start in key_positions:
        has_key_start = True

    t0_mod = start_tick % period
    start_state = (start[0], start[1], bool(has_key_start), int(open_doors_mask_start), t0_mod)

    tie = 0
    frontier: list[tuple[int, int, int, tuple[int, int, bool, int, int]]] = []
    heapq.heappush(frontier, (_manhattan(start, goal), 0, tie, start_state))

    g_scores: dict[tuple[int, int, bool, int, int], int] = {start_state: 0}
    came_from: dict[
        tuple[int, int, bool, int, int], tuple[tuple[int, int, bool, int, int], int]
    ] = {}
    nodes_expanded = 0

    def _is_safe_after_step(
        old_agent: tuple[int, int],
        new_agent: tuple[int, int],
        t_mod: int,
    ) -> bool:
        if new_agent == goal:
            return True
        prev_hz = hz_at[t_mod]
        next_hz = hz_at[(t_mod + 1) % period]
        for old_h, new_h in zip(prev_hz, next_hz, strict=True):
            if new_h == new_agent:
                return False
            if old_h == new_agent and new_h == old_agent:
                return False
        return True

    while frontier and nodes_expanded < max_expansions:
        _, g, _, state = heapq.heappop(frontier)
        if g > g_scores.get(state, 10**9):
            continue

        r, c, has_key, open_mask, t_mod = state
        nodes_expanded += 1

        if (r, c) == goal:
            actions, path = _reconstruct_plan(state, came_from)
            return AStarResult(
                solvable=True,
                actions=actions,
                path=path,
                cost=g,
                nodes_expanded=nodes_expanded,
                requires_key=(open_mask != 0),
                planner="spacetime_astar",
            )

        if g >= max_time_steps:
            continue

        next_t_mod = (t_mod + 1) % period

        for act in DETERMINISTIC_MOVE_ORDER:
            dr, dc = ACTION_DELTAS[act]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue
            cell = int(grid[nr, nc])
            if cell == CellType.WALL:
                continue
            if cell == CellType.DOOR and not (open_mask & door_bit[(nr, nc)]):
                continue
            step_cost = 1
            if cell == CellType.TRAP:
                if avoid_traps:
                    continue
                step_cost = trap_cost

            if not _is_safe_after_step((r, c), (nr, nc), t_mod):
                continue

            next_has_key = has_key or ((nr, nc) in key_positions)
            next_state = (nr, nc, next_has_key, open_mask, next_t_mod)
            next_g = g + step_cost
            if next_g < g_scores.get(next_state, 10**9):
                g_scores[next_state] = next_g
                came_from[next_state] = (state, int(act))
                tie += 1
                h = _manhattan((nr, nc), goal)
                heapq.heappush(frontier, (next_g + h, next_g, tie, next_state))

        if _is_safe_after_step((r, c), (r, c), t_mod):
            new_mask = open_mask
            if has_key and door_positions:
                for act in DETERMINISTIC_MOVE_ORDER:
                    dr, dc = ACTION_DELTAS[act]
                    bit = door_bit.get((r + dr, c + dc))
                    if bit is not None and not (new_mask & bit):
                        new_mask |= bit
            next_state = (r, c, has_key, new_mask, next_t_mod)
            next_g = g + 1
            if next_g < g_scores.get(next_state, 10**9):
                g_scores[next_state] = next_g
                came_from[next_state] = (state, int(Action.INTERACT))
                tie += 1
                h = _manhattan((r, c), goal)
                heapq.heappush(frontier, (next_g + h, next_g, tie, next_state))

    return AStarResult(solvable=False, nodes_expanded=nodes_expanded, planner="spacetime_astar")


def solve_expert(
    map_spec: MapSpec,
    *,
    avoid_traps: bool = True,
    start_override: tuple[int, int] | None = None,
    has_key_start: bool = False,
    open_doors_mask_start: int = 0,
    start_tick: int = 0,
    max_time_steps: int = 100,
) -> AStarResult:
    """Unified deterministic oracle: space-time A* on hazard maps, static A* otherwise."""
    if map_spec.hazards:
        return solve_spacetime_astar(
            map_spec,
            avoid_traps=avoid_traps,
            start_override=start_override,
            has_key_start=has_key_start,
            open_doors_mask_start=open_doors_mask_start,
            start_tick=start_tick,
            max_time_steps=max_time_steps,
        )
    return solve_static_astar(
        map_spec,
        avoid_traps=avoid_traps,
        start_override=start_override,
        has_key_start=has_key_start,
        open_doors_mask_start=open_doors_mask_start,
    )


# Explicit alias retained for clarity.
solve_astar = solve_static_astar
