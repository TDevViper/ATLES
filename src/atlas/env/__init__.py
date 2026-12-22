"""ATLAS grid world environment, procedural generator, and A* planners."""

from atlas.env.astar import (
    DETERMINISTIC_MOVE_ORDER,
    AStarResult,
    hazard_period,
    solve_astar,
    solve_expert,
    solve_spacetime_astar,
    solve_static_astar,
)
from atlas.env.dataset import (
    compute_file_sha256,
    load_split,
    save_splits,
    verify_cross_split_report,
    verify_no_family_leakage,
)
from atlas.env.generator import generate_map_family, generate_splits
from atlas.env.gridworld import (
    NUM_BASE_CHANNELS,
    NUM_OBS_CHANNELS,
    NUM_PHASE_CHANNELS,
    GridWorldEnv,
)
from atlas.env.types import Action, CellType, Difficulty, HazardSpec, MapSpec, TaskConfig

__all__ = [
    "AStarResult",
    "Action",
    "CellType",
    "DETERMINISTIC_MOVE_ORDER",
    "Difficulty",
    "GridWorldEnv",
    "HazardSpec",
    "MapSpec",
    "NUM_BASE_CHANNELS",
    "NUM_OBS_CHANNELS",
    "NUM_PHASE_CHANNELS",
    "TaskConfig",
    "compute_file_sha256",
    "generate_map_family",
    "generate_splits",
    "hazard_period",
    "load_split",
    "save_splits",
    "solve_astar",
    "solve_expert",
    "solve_spacetime_astar",
    "solve_static_astar",
    "verify_cross_split_report",
    "verify_no_family_leakage",
]
