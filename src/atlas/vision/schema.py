"""Shared class legend and grid conversion helpers for Module 1 sketch-to-world."""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from atlas.env.types import CellType, HazardSpec, MapSpec


class SketchClass(IntEnum):
    """Per-cell classification legend (9 classes including rejection)."""

    EMPTY = 0
    WALL = 1
    START = 2
    GOAL = 3
    KEY = 4
    DOOR = 5
    TRAP = 6
    HAZARD = 7
    UNKNOWN = 8  # Rejection class: smudges, partial, overlapping, out-of-legend


CLASS_NAMES: tuple[str, ...] = (
    "empty",
    "wall",
    "start",
    "goal",
    "key",
    "door",
    "trap",
    "hazard",
    "unknown",
)
NUM_CLASSES = len(CLASS_NAMES)
KNOWN_CLASS_IDS: tuple[int, ...] = tuple(range(8))

SYMBOL_LEGEND_DESCRIPTION: dict[str, str] = {
    "empty": "Blank cell (may include paper texture, shadow, light stray speck).",
    "wall": "Filled dark block, dense cross-hatching, or heavy X-filled square.",
    "start": "Hand-drawn letter 'S' (or circled start dot variant).",
    "goal": "Hand-drawn letter 'G' or 5-point star.",
    "key": "Key glyph (ring + stem + teeth) or letter 'K'.",
    "door": "Rectangle with vertical bar / keyhole or letter 'D'.",
    "trap": "Triangle / spike ('^' or triangle) or letter 'T'.",
    "hazard": "Lightning / diamond hazard mark or letter 'H'.",
    "unknown": (
        "Rejection class: smudges, partial/clipped symbols, double-drawn overlaps, "
        "out-of-legend marks (e.g. A,B,C,E,F,?,0-9), and heavy scribbles."
    ),
}

REJECTION_SUBTYPES: tuple[str, ...] = (
    "smudge",
    "partial_symbol",
    "double_drawn",
    "out_of_legend",
    "heavy_blotch",
)


def map_spec_to_label_grid(spec: MapSpec) -> np.ndarray:
    """Convert a ground-truth MapSpec into an (H, W) int64 SketchClass grid."""
    h, w = spec.height, spec.width
    labels = np.full((h, w), SketchClass.EMPTY, dtype=np.int64)
    grid = spec.grid
    labels[grid == CellType.WALL] = SketchClass.WALL
    labels[grid == CellType.GOAL] = SketchClass.GOAL
    labels[grid == CellType.KEY] = SketchClass.KEY
    labels[grid == CellType.DOOR] = SketchClass.DOOR
    labels[grid == CellType.TRAP] = SketchClass.TRAP
    labels[grid == CellType.HAZARD] = SketchClass.HAZARD
    for hz in spec.hazards:
        r, c = hz.path[hz.start_index]
        labels[r, c] = SketchClass.HAZARD
    sr, sc = spec.start
    gr, gc = spec.goal
    labels[sr, sc] = SketchClass.START
    labels[gr, gc] = SketchClass.GOAL
    return labels


def cells_to_map_spec(
    pred_labels: np.ndarray,
    reference_spec: MapSpec,
) -> tuple[MapSpec | None, str]:
    """Convert predicted (H, W) SketchClass labels back to a MapSpec for A* check.

    Note: A single static sketch cannot show moving-hazard velocity/patrol paths.
    When a hazard cell is predicted at a true hazard start position, we inherit
    that hazard's patrol spec from `reference_spec`; hallucinated hazard cells
    become stationary 1-cell hazards (disclosed in reports).
    """
    h, w = pred_labels.shape
    if np.any(pred_labels == SketchClass.UNKNOWN):
        return None, "contains_unknown"
    starts = np.argwhere(pred_labels == SketchClass.START)
    goals = np.argwhere(pred_labels == SketchClass.GOAL)
    if len(starts) != 1:
        return None, f"invalid_start_count_{len(starts)}"
    if len(goals) != 1:
        return None, f"invalid_goal_count_{len(goals)}"

    grid = np.full((h, w), CellType.EMPTY, dtype=np.int8)
    grid[pred_labels == SketchClass.WALL] = CellType.WALL
    grid[pred_labels == SketchClass.TRAP] = CellType.TRAP
    grid[pred_labels == SketchClass.KEY] = CellType.KEY
    grid[pred_labels == SketchClass.DOOR] = CellType.DOOR
    start = (int(starts[0, 0]), int(starts[0, 1]))
    goal = (int(goals[0, 0]), int(goals[0, 1]))
    grid[goal[0], goal[1]] = CellType.GOAL

    # Match predicted hazard positions to reference patrols; extra predictions stay stationary
    ref_hz_by_start = {hz.path[hz.start_index]: hz for hz in reference_spec.hazards}
    hz_positions = np.argwhere(pred_labels == SketchClass.HAZARD)
    hazards: list[HazardSpec] = []
    for r, c in hz_positions:
        pos = (int(r), int(c))
        if pos in ref_hz_by_start:
            hazards.append(ref_hz_by_start[pos])
        else:
            hazards.append(HazardSpec(path=(pos,), start_index=0, direction=1))

    spec = MapSpec(
        map_id=f"{reference_spec.map_id}_pred",
        family_id=reference_spec.family_id,
        archetype=reference_spec.archetype,
        difficulty=reference_spec.difficulty,
        grid=grid.astype(np.uint8),
        start=start,
        goal=goal,
        hazards=tuple(hazards),
        split=reference_spec.split,
        seed=reference_spec.seed,
        astar_steps=None,
    )
    return spec, "ok"
