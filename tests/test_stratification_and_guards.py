"""Tests for strict difficulty-stratified subsets, splits_v2 leakage, and test_v2 access guard."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from atlas.env import (
    Difficulty,
    compute_file_sha256,
    generate_splits,
    load_split,
    verify_no_family_leakage,
)
from atlas.imitation import build_nested_subsets, generate_expert_demos, save_demos

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_difficulty_stratified_nested_subsets(tmp_path: Path) -> None:
    splits = generate_splits(
        difficulties=[
            Difficulty.STATIC_MAZE,
            Difficulty.KEYS_DOORS,
            Difficulty.TRAPS,
            Difficulty.MOVING_HAZARDS,
        ],
        families_per_difficulty={"train": 10},
        variants_per_family=3,
        size=10,
        master_seed=777,
    )
    demos, dropped = generate_expert_demos(splits["train"], include_hazard_phase=True)
    assert len(dropped) == 0

    # Check index records per-difficulty counts
    save_demos(demos, tmp_path / "demos", seed=0, include_hazard_phase=True)
    index = json.loads((tmp_path / "demos" / "index.json").read_text(encoding="utf-8"))
    assert "difficulty_counts" in index
    assert sum(index["difficulty_counts"].values()) == len(demos)

    ks = [4, 8, 16, 32, 64, 100]
    for seed in (0, 1, 2):
        subsets = build_nested_subsets(demos, ks, seed=seed)
        for k in ks:
            counts = Counter(ep.difficulty for ep in subsets[k])
            assert len(counts) == 4, f"Missing difficulty at k={k}, seed={seed}: {counts}"
            spread = max(counts.values()) - min(counts.values())
            assert spread <= 1, f"Spread {spread} > 1 at k={k}, seed={seed}: {counts}"

        # Assert subset(k) is strictly contained in subset(2k)
        for k in (4, 8, 16, 32):
            ids_small = {ep.map_id for ep in subsets[k]}
            ids_big = {ep.map_id for ep in subsets[2 * k]}
            assert ids_small.issubset(ids_big)


def test_only_final_eval_may_load_test_v2() -> None:
    """Fail if any script outside final_eval.py (and build_splits_v2.py) touches test_v2."""
    allowed = {"final_eval.py", "build_splits_v2.py"}
    offenders: list[str] = []
    for folder in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
        for path in folder.rglob("*.py"):
            if path.name in allowed:
                continue
            text = path.read_text(encoding="utf-8")
            if "test_v2" in text:
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"Unauthorized references to test_v2 in: {offenders}"


def test_splits_v2_leakage_and_sha256_integrity() -> None:
    v2_dir = REPO_ROOT / "data" / "generated" / "splits_v2"
    if not (v2_dir / "test_v2.json").exists():
        pytest.skip("splits_v2 not generated yet")

    all_splits = {
        name: load_split(v2_dir, name) for name in ("train", "val", "dev_test", "test_v2")
    }
    verify_no_family_leakage(all_splits)

    # Confirm pool sizes meet the spec
    assert len(all_splits["train"]) >= 1500
    assert len({m.family_id for m in all_splits["train"]}) >= 300
    assert len(all_splits["test_v2"]) == 320
    assert len({m.family_id for m in all_splits["test_v2"]}) == 80

    # Verify SHA-256 lock on test_v2.json
    expected = (v2_dir / "test_v2.sha256").read_text(encoding="utf-8").split()[0]
    actual = compute_file_sha256(v2_dir / "test_v2.json")
    assert actual == expected, "test_v2.json SHA-256 mismatch!"


def test_only_select_on_val_b_may_load_val_b() -> None:
    """Fail if any script outside select_on_val_b/build_val_b/final_eval loads val_b."""
    allowed = {"select_on_val_b.py", "build_val_b.py", "final_eval.py"}
    offenders: list[str] = []
    for folder in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
        for path in folder.rglob("*.py"):
            if path.name in allowed:
                continue
            text = path.read_text(encoding="utf-8")
            if "val_b" in text:
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"Unauthorized references to val_b in: {offenders}"
