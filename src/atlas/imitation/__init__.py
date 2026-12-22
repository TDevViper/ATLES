"""Imitation learning (behavior cloning, demo dataset utilities, DAgger)."""

from atlas.imitation.bc import BCTrainResult, make_bc_agent, train_bc
from atlas.imitation.dagger import DAggerRoundResult, run_dagger
from atlas.imitation.demos import (
    DemoEpisode,
    action_distribution,
    build_nested_subsets,
    check_observation_consistency,
    flatten_episodes,
    generate_expert_demos,
    load_demos,
    order_episodes_family_stratified,
    save_demos,
    verify_demo_leakage,
)

__all__ = [
    "BCTrainResult",
    "DAggerRoundResult",
    "DemoEpisode",
    "action_distribution",
    "build_nested_subsets",
    "check_observation_consistency",
    "flatten_episodes",
    "generate_expert_demos",
    "load_demos",
    "make_bc_agent",
    "order_episodes_family_stratified",
    "run_dagger",
    "save_demos",
    "train_bc",
    "verify_demo_leakage",
]
