"""Unit tests for procedural map generation and family-level split isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.env import (
    Difficulty,
    generate_splits,
    load_split,
    save_splits,
    solve_expert,
    verify_no_family_leakage,
)


def test_generate_splits_all_solvable_and_no_leakage() -> None:
    splits = generate_splits(
        difficulties=[
            Difficulty.STATIC_MAZE,
            Difficulty.KEYS_DOORS,
            Difficulty.TRAPS,
            Difficulty.MOVING_HAZARDS,
        ],
        families_per_difficulty={"train": 4, "val": 2, "test": 2},
        variants_per_family=2,
        size=10,
        master_seed=123,
    )
    verify_no_family_leakage(splits)

    for split_name, maps in splits.items():
        assert len(maps) == 4 * {"train": 4, "val": 2, "test": 2}[split_name] * 2
        for spec in maps:
            assert spec.height == 10 and spec.width == 10
            assert spec.astar_steps is not None and spec.astar_steps >= 2
            res = solve_expert(spec, avoid_traps=True)
            assert res.solvable is True
            assert res.cost == spec.astar_steps
            if spec.difficulty == Difficulty.KEYS_DOORS:
                assert res.requires_key is True
            if spec.difficulty == Difficulty.MOVING_HAZARDS:
                assert len(spec.hazards) >= 1


def test_generate_splits_deterministic() -> None:
    kwargs = dict(
        difficulties=[Difficulty.STATIC_MAZE, Difficulty.KEYS_DOORS],
        families_per_difficulty={"train": 2, "test": 2},
        variants_per_family=2,
        size=10,
        master_seed=999,
    )
    s1 = generate_splits(**kwargs)
    s2 = generate_splits(**kwargs)
    for split_name in s1:
        assert [m.layout_hash() for m in s1[split_name]] == [
            m.layout_hash() for m in s2[split_name]
        ]


def test_save_and_load_splits_roundtrip(tmp_path: Path) -> None:
    splits = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE, Difficulty.MOVING_HAZARDS],
        families_per_difficulty={"train": 2, "test": 1},
        variants_per_family=2,
        size=10,
        master_seed=42,
    )
    save_splits(splits, tmp_path)
    loaded = load_split(tmp_path, "test")
    assert len(loaded) == len(splits["test"])
    assert [m.layout_hash() for m in loaded] == [m.layout_hash() for m in splits["test"]]


def test_leakage_check_catches_shared_family() -> None:
    splits = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE],
        families_per_difficulty={"train": 1, "test": 1},
        variants_per_family=1,
        size=10,
        master_seed=7,
    )
    # Force a family leak between train and test.
    leaked_map = splits["train"][0]
    splits["test"].append(leaked_map)
    with pytest.raises(ValueError, match="leakage|Duplicate"):
        verify_no_family_leakage(splits)
