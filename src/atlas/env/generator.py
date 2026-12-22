"""Procedural map generator with structural archetypes, family splits, and A* checks."""

from __future__ import annotations

from collections import deque

import numpy as np

from atlas.env.astar import solve_expert
from atlas.env.types import CellType, Difficulty, HazardSpec, MapSpec
from atlas.utils.seeding import derive_seed

ARCHETYPES: tuple[str, ...] = (
    "corridor_v",
    "corridor_h",
    "rooms_2x2",
    "pillars",
    "random_obstacles",
)


def _empty_bordered_grid(size: int) -> np.ndarray:
    grid = np.full((size, size), CellType.EMPTY, dtype=np.uint8)
    grid[0, :] = CellType.WALL
    grid[-1, :] = CellType.WALL
    grid[:, 0] = CellType.WALL
    grid[:, -1] = CellType.WALL
    return grid


def _bfs_reachable(
    grid: np.ndarray,
    start: tuple[int, int],
    blocked: set[int] | None = None,
) -> dict[tuple[int, int], int]:
    """Compute BFS distances from start avoiding wall/blocked cell types."""
    if blocked is None:
        blocked = {int(CellType.WALL), int(CellType.DOOR)}
    h, w = grid.shape
    dists: dict[tuple[int, int], int] = {start: 0}
    queue: deque[tuple[int, int]] = deque([start])
    while queue:
        r, c = queue.popleft()
        d = dists[(r, c)]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in dists:
                if int(grid[nr, nc]) not in blocked:
                    dists[(nr, nc)] = d + 1
                    queue.append((nr, nc))
    return dists


def _build_wall_skeleton(archetype: str, size: int, rng: np.random.Generator) -> np.ndarray:
    """Create a base wall skeleton representing one map family."""
    grid = _empty_bordered_grid(size)
    inner = list(range(1, size - 1))

    if archetype == "corridor_v":
        wall_cols = sorted(
            rng.choice(range(2, size - 2), size=min(2, max(1, size // 5)), replace=False).tolist()
        )
        # Ensure walls aren't immediately adjacent so corridors are navigable.
        filtered_cols: list[int] = []
        for col in wall_cols:
            if not filtered_cols or col - filtered_cols[-1] >= 2:
                filtered_cols.append(int(col))
        for col in filtered_cols:
            grid[1 : size - 1, col] = CellType.WALL
            gap = int(rng.choice(inner))
            grid[gap, col] = CellType.EMPTY

    elif archetype == "corridor_h":
        wall_rows = sorted(
            rng.choice(range(2, size - 2), size=min(2, max(1, size // 5)), replace=False).tolist()
        )
        filtered_rows: list[int] = []
        for row in wall_rows:
            if not filtered_rows or row - filtered_rows[-1] >= 2:
                filtered_rows.append(int(row))
        for row in filtered_rows:
            grid[row, 1 : size - 1] = CellType.WALL
            gap = int(rng.choice(inner))
            grid[row, gap] = CellType.EMPTY

    elif archetype == "rooms_2x2":
        split_r = int(rng.integers(3, size - 3))
        split_c = int(rng.integers(3, size - 3))
        grid[split_r, 1 : size - 1] = CellType.WALL
        grid[1 : size - 1, split_c] = CellType.WALL
        # Carve doorways into each wall segment so all 4 rooms connect.
        left_gap = int(rng.integers(1, split_c))
        right_gap = int(rng.integers(split_c + 1, size - 1))
        top_gap = int(rng.integers(1, split_r))
        bottom_gap = int(rng.integers(split_r + 1, size - 1))
        grid[split_r, left_gap] = CellType.EMPTY
        grid[split_r, right_gap] = CellType.EMPTY
        grid[top_gap, split_c] = CellType.EMPTY
        grid[bottom_gap, split_c] = CellType.EMPTY

    elif archetype == "pillars":
        density = float(rng.uniform(0.35, 0.7))
        for r in range(2, size - 2, 2):
            for c in range(2, size - 2, 2):
                if rng.random() < density:
                    grid[r, c] = CellType.WALL
        # Add 1-2 short connecting segments for variety.
        num_segs = int(rng.integers(1, 3))
        for _ in range(num_segs):
            sr = int(rng.integers(2, size - 2))
            sc = int(rng.integers(2, size - 2))
            dr, dc = (0, 1) if rng.random() < 0.5 else (1, 0)
            nr, nc = sr + dr, sc + dc
            if 1 < nr < size - 1 and 1 < nc < size - 1:
                grid[sr, sc] = CellType.WALL
                grid[nr, nc] = CellType.WALL

    elif archetype == "random_obstacles":
        density = float(rng.uniform(0.18, 0.30))
        for r in range(1, size - 1):
            for c in range(1, size - 1):
                if rng.random() < density:
                    grid[r, c] = CellType.WALL
    else:
        raise ValueError(f"Unknown archetype: {archetype}")

    return grid


def _build_locked_room_grid(
    size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Build a guaranteed key-and-door map where the goal lies behind a single locked door.

    Returns (grid, start, goal, key_pos, door_pos).
    """
    grid = _empty_bordered_grid(size)
    orientation = "vertical" if rng.random() < 0.5 else "horizontal"

    if orientation == "vertical":
        div = int(rng.integers(size // 2, size - 3))
        door_r = int(rng.integers(2, size - 2))
        grid[1 : size - 1, div] = CellType.WALL
        grid[door_r, div] = CellType.DOOR
        door_pos = (door_r, div)

        # Light obstacles on the left (key/start) side
        left_cells = [
            (r, c) for r in range(1, size - 1) for c in range(1, div)
        ]
        right_cells = [
            (r, c) for r in range(1, size - 1) for c in range(div + 1, size - 1)
        ]
        # Avoid blocking directly in front of the door.
        protected = {(door_r, div - 1), (door_r, div + 1)}
    else:
        div = int(rng.integers(size // 2, size - 3))
        door_c = int(rng.integers(2, size - 2))
        grid[div, 1 : size - 1] = CellType.WALL
        grid[div, door_c] = CellType.DOOR
        door_pos = (div, door_c)

        left_cells = [
            (r, c) for r in range(1, div) for c in range(1, size - 1)
        ]
        right_cells = [
            (r, c) for r in range(div + 1, size - 1) for c in range(1, size - 1)
        ]
        protected = {(div - 1, door_c), (div + 1, door_c)}

    # Sprinkle light obstacles on both sides (density ~14%).
    for r, c in left_cells + right_cells:
        if (r, c) in protected:
            continue
        if rng.random() < 0.14:
            grid[r, c] = CellType.WALL

    left_empty = [pos for pos in left_cells if grid[pos] == CellType.EMPTY]
    right_empty = [pos for pos in right_cells if grid[pos] == CellType.EMPTY]
    if len(left_empty) < 3 or len(right_empty) < 2:
        raise RuntimeError("Insufficient empty cells for locked room")

    # Pick start & key on left side, goal on right side (prefer distant goal).
    start = left_empty[int(rng.integers(0, len(left_empty)))]
    dists_from_start = _bfs_reachable(grid, start)
    reachable_left = [p for p in left_empty if p in dists_from_start and p != start]
    if not reachable_left:
        raise RuntimeError("No reachable key cell")
    # Choose key among farther half of reachable left cells.
    reachable_left.sort(key=lambda p: dists_from_start[p])
    key_candidates = reachable_left[len(reachable_left) // 2 :]
    key_pos = key_candidates[int(rng.integers(0, len(key_candidates)))]
    grid[key_pos] = CellType.KEY

    # Verify door is reachable from start without unlocking.
    door_entry = [p for p in protected if p in left_empty]
    if not door_entry or door_entry[0] not in dists_from_start:
        raise RuntimeError("Door not reachable from start")

    # Pick goal reachable from the right-side door entry.
    goal_entry = [p for p in protected if p in right_empty]
    if not goal_entry:
        raise RuntimeError("Goal side door entry blocked")
    dists_right = _bfs_reachable(grid, goal_entry[0])
    reachable_right = [p for p in right_empty if p in dists_right]
    if not reachable_right:
        raise RuntimeError("No reachable goal cell")
    goal = reachable_right[int(rng.integers(0, len(reachable_right)))]
    grid[goal] = CellType.GOAL

    return grid, start, goal, key_pos, door_pos


def _pick_start_and_goal(
    grid: np.ndarray,
    rng: np.random.Generator,
    min_dist: int,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    empty = [
        (r, c)
        for r in range(1, grid.shape[0] - 1)
        for c in range(1, grid.shape[1] - 1)
        if grid[r, c] == CellType.EMPTY
    ]
    if len(empty) < 4:
        return None
    for _ in range(12):
        start = empty[int(rng.integers(0, len(empty)))]
        dists = _bfs_reachable(grid, start)
        far_cells = [p for p, d in dists.items() if d >= min_dist and p != start]
        if far_cells:
            goal = far_cells[int(rng.integers(0, len(far_cells)))]
            return start, goal
    return None


def _place_traps(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    num_traps: int,
    rng: np.random.Generator,
) -> int:
    """Place traps on empty cells (never on start/goal/key/door)."""
    candidates = [
        (r, c)
        for r in range(1, grid.shape[0] - 1)
        for c in range(1, grid.shape[1] - 1)
        if grid[r, c] == CellType.EMPTY and (r, c) not in (start, goal)
    ]
    if not candidates:
        return 0
    rng.shuffle(candidates)
    placed = 0
    for pos in candidates:
        if placed >= num_traps:
            break
        grid[pos] = CellType.TRAP
        # Keep placement only if a trap-free path still exists? We validate full map via A* after.
        placed += 1
    return placed


def _sample_hazards(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    num_hazards: int,
    rng: np.random.Generator,
) -> tuple[HazardSpec, ...]:
    """Sample deterministic horizontal/vertical patrol segments of length 2 to 5."""
    h, w = grid.shape
    segments: list[tuple[tuple[int, int], ...]] = []
    # Find straight runs of EMPTY cells not overlapping start or goal.
    for r in range(1, h - 1):
        run: list[tuple[int, int]] = []
        for c in range(1, w - 1):
            if grid[r, c] == CellType.EMPTY and (r, c) != start:
                run.append((r, c))
            else:
                if len(run) >= 3:
                    segments.append(tuple(run))
                run = []
        if len(run) >= 3:
            segments.append(tuple(run))
    for c in range(1, w - 1):
        run = []
        for r in range(1, h - 1):
            if grid[r, c] == CellType.EMPTY and (r, c) != start:
                run.append((r, c))
            else:
                if len(run) >= 3:
                    segments.append(tuple(run))
                run = []
        if len(run) >= 3:
            segments.append(tuple(run))

    # Exclude goal cell from patrol paths so hazards never camp on the goal.
    segments = [seg for seg in segments if goal not in seg]
    if not segments:
        return ()

    rng.shuffle(segments)
    hazards: list[HazardSpec] = []
    used_cells: set[tuple[int, int]] = set()
    for seg in segments:
        if len(hazards) >= num_hazards:
            break
        if len(seg) > 5:
            offset = int(rng.integers(0, len(seg) - 4))
            sub = seg[offset : offset + 5]
        else:
            sub = seg
        # Avoid overlapping hazard patrols.
        if any(cell in used_cells for cell in sub):
            continue
        # Ensure hazard doesn't start adjacent to start to prevent unfair instant hits.
        start_idx = int(rng.integers(0, len(sub)))
        hr, hc = sub[start_idx]
        if abs(hr - start[0]) + abs(hc - start[1]) <= 1:
            alt_indices = [
                i for i, (r, c) in enumerate(sub) if abs(r - start[0]) + abs(c - start[1]) > 1
            ]
            if not alt_indices:
                continue
            start_idx = int(rng.choice(alt_indices))
        direction = 1 if rng.random() < 0.5 else -1
        hazards.append(HazardSpec(path=sub, start_index=start_idx, direction=direction))
        used_cells.update(sub)
    return tuple(hazards)


def generate_map_family(
    *,
    difficulty: Difficulty,
    family_id: str,
    split: str,
    family_seed: int,
    variants: int = 3,
    size: int = 10,
    archetype: str | None = None,
    max_attempts: int = 80,
) -> list[MapSpec]:
    """Generate a family of related solvable maps sharing a base wall layout.

    All variants share `family_id` and `split` so near-duplicates never leak across splits.
    """
    if size < 6 or size > 16:
        raise ValueError(f"Grid size must be between 6 and 16, got {size}")

    family_rng = np.random.default_rng(family_seed)
    if archetype is None:
        if difficulty in (Difficulty.KEYS_DOORS, Difficulty.COMBINED):
            archetype = "locked_room"
        else:
            archetype = str(ARCHETYPES[int(family_rng.integers(0, len(ARCHETYPES)))])

    base_skeleton: np.ndarray | None = None
    if difficulty not in (Difficulty.KEYS_DOORS, Difficulty.COMBINED):
        base_skeleton = _build_wall_skeleton(archetype, size, family_rng)

    maps: list[MapSpec] = []
    min_dist = max(4, size - 3)

    for v in range(variants):
        variant_seed = derive_seed(family_seed, "variant", v)
        accepted: MapSpec | None = None

        for attempt in range(max_attempts):
            attempt_seed = derive_seed(variant_seed, "attempt", attempt)
            rng = np.random.default_rng(attempt_seed)

            hazards: tuple[HazardSpec, ...] = ()
            if difficulty in (Difficulty.KEYS_DOORS, Difficulty.COMBINED):
                try:
                    grid, start, goal, key_pos, door_pos = _build_locked_room_grid(size, rng)
                except RuntimeError:
                    continue
                if difficulty == Difficulty.COMBINED:
                    _place_traps(grid, start, goal, num_traps=max(2, size // 3), rng=rng)
                    hazards = _sample_hazards(
                        grid, start, goal, num_hazards=max(1, size // 6), rng=rng
                    )
                    if not hazards:
                        continue
            else:
                assert base_skeleton is not None
                grid = base_skeleton.copy()
                # Minor wall mutation for non-identical variants (keeps same family skeleton).
                if v > 0 and rng.random() < 0.5:
                    inner_walls = [
                        (r, c)
                        for r in range(1, size - 1)
                        for c in range(1, size - 1)
                        if grid[r, c] == CellType.WALL
                    ]
                    if inner_walls:
                        wr, wc = inner_walls[int(rng.integers(0, len(inner_walls)))]
                        grid[wr, wc] = CellType.EMPTY

                picked = _pick_start_and_goal(grid, rng, min_dist=min_dist)
                if picked is None:
                    continue
                start, goal = picked
                grid[goal] = CellType.GOAL

                if difficulty == Difficulty.TRAPS:
                    _place_traps(grid, start, goal, num_traps=max(3, size // 2), rng=rng)
                elif difficulty == Difficulty.MOVING_HAZARDS:
                    # Optional light traps + moving hazards
                    _place_traps(grid, start, goal, num_traps=max(1, size // 5), rng=rng)
                    hazards = _sample_hazards(
                        grid, start, goal, num_hazards=max(1, size // 5), rng=rng
                    )
                    if not hazards:
                        continue

            map_id = f"{difficulty.value}_{split}_{family_id}_v{v:02d}"
            candidate = MapSpec(
                map_id=map_id,
                family_id=family_id,
                archetype=archetype,
                difficulty=difficulty,
                grid=grid,
                start=start,
                goal=goal,
                hazards=hazards,
                split=split,
                seed=attempt_seed,
            )

            result = solve_expert(candidate, avoid_traps=True)
            if not result.solvable or result.cost is None or result.cost < 2:
                continue
            if (
                difficulty in (Difficulty.KEYS_DOORS, Difficulty.COMBINED)
                and not result.requires_key
            ):
                continue

            accepted = MapSpec(
                map_id=candidate.map_id,
                family_id=candidate.family_id,
                archetype=candidate.archetype,
                difficulty=candidate.difficulty,
                grid=candidate.grid,
                start=candidate.start,
                goal=candidate.goal,
                hazards=candidate.hazards,
                split=candidate.split,
                seed=candidate.seed,
                astar_steps=result.cost,
                metadata={
                    "astar_nodes_expanded": result.nodes_expanded,
                    "astar_planner": result.planner,
                    "requires_key": result.requires_key,
                    "num_traps": int((candidate.grid == CellType.TRAP).sum()),
                    "num_hazards": len(candidate.hazards),
                },
            )
            break

        if accepted is None:
            # Retry with a fresh skeleton for non-locked-room difficulties.
            if difficulty not in (Difficulty.KEYS_DOORS, Difficulty.COMBINED):
                fallback_seed = derive_seed(family_seed, "fallback", v)
                fallback_rng = np.random.default_rng(fallback_seed)
                base_skeleton = _build_wall_skeleton("random_obstacles", size, fallback_rng)
                retry = generate_map_family(
                    difficulty=difficulty,
                    family_id=family_id,
                    split=split,
                    family_seed=fallback_seed,
                    variants=1,
                    size=size,
                    archetype="random_obstacles",
                    max_attempts=max_attempts,
                )
                first = retry[0]
                accepted = MapSpec(
                    map_id=f"{difficulty.value}_{split}_{family_id}_v{v:02d}",
                    family_id=family_id,
                    archetype=first.archetype,
                    difficulty=first.difficulty,
                    grid=first.grid,
                    start=first.start,
                    goal=first.goal,
                    hazards=first.hazards,
                    split=split,
                    seed=first.seed,
                    astar_steps=first.astar_steps,
                    metadata=first.metadata,
                )
            else:
                raise RuntimeError(
                    f"Failed to generate solvable map for {difficulty.value}/{family_id}/v{v}"
                )

        maps.append(accepted)

    return maps


def generate_splits(
    *,
    difficulties: list[Difficulty],
    families_per_difficulty: dict[str, int],
    variants_per_family: int = 3,
    size: int = 10,
    master_seed: int = 2026,
) -> dict[str, list[MapSpec]]:
    """Generate train/val/test map splits with strict map-family isolation."""
    splits: dict[str, list[MapSpec]] = {name: [] for name in families_per_difficulty}

    for diff in difficulties:
        family_counter = 0
        for split_name, num_families in families_per_difficulty.items():
            for _ in range(num_families):
                family_id = f"f{family_counter:04d}"
                family_counter += 1
                family_seed = derive_seed(master_seed, diff.value, split_name, family_id)
                family_maps = generate_map_family(
                    difficulty=diff,
                    family_id=f"{diff.value}_{family_id}",
                    split=split_name,
                    family_seed=family_seed,
                    variants=variants_per_family,
                    size=size,
                )
                splits[split_name].extend(family_maps)

    return splits
