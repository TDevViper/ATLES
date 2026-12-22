"""Integration tests for baselines and the fixed-map evaluation harness."""

from __future__ import annotations

from pathlib import Path

from atlas.baselines import AStarAgent, RandomAgent, RuleAgent
from atlas.env import Difficulty, TaskConfig, generate_splits
from atlas.utils.eval import evaluate_agents


def test_evaluation_harness_and_astar_optimality(tmp_path: Path) -> None:
    splits = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE, Difficulty.KEYS_DOORS, Difficulty.TRAPS],
        families_per_difficulty={"test": 3},
        variants_per_family=2,
        size=10,
        master_seed=314,
    )
    agents = {
        "random": lambda seed: RandomAgent(seed=seed),
        "rule": lambda seed: RuleAgent(seed=seed),
        "astar": lambda seed: AStarAgent(avoid_traps=True),
    }
    episodes_df, per_seed_df, summary_df = evaluate_agents(
        agents=agents,
        maps=splits["test"],
        seeds=[0, 1, 2],
        task=TaskConfig(max_steps=100),
        output_dir=tmp_path,
    )

    assert len(episodes_df) == len(agents) * 3 * len(splits["test"])
    assert not per_seed_df.empty
    assert not summary_df.empty

    # A* must solve 100% of static, keys_doors, and trap maps with path_ratio == 1.0.
    astar_rows = summary_df[summary_df["agent"] == "astar"]
    assert (astar_rows["success_rate_mean"] == 1.0).all()
    assert (astar_rows["path_ratio_mean"] == 1.0).all()

    # Check output artifacts exist.
    for fname in ("episodes.csv", "per_seed.csv", "summary.csv", "summary.md"):
        assert (tmp_path / fname).exists()
