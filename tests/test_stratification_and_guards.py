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
    """Fail if any script outside allowlist touches test_v2."""
    # hash_splits.py is a one-time post-final_eval.lock helper exporting opaque hashes only.
    # near_duplicates.py: test_v2 already spent, final_eval.lock exists;
    # output is ids and distances only.
    allowed = {"final_eval.py", "build_splits_v2.py", "hash_splits.py", "near_duplicates.py"}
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
    """Fail if any script outside allowlist loads val_b."""
    # hash_splits.py is a one-time post-final_eval.lock helper exporting opaque hashes only.
    allowed = {"select_on_val_b.py", "build_val_b.py", "final_eval.py", "hash_splits.py"}
    offenders: list[str] = []
    for folder in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
        for path in folder.rglob("*.py"):
            if path.name in allowed:
                continue
            text = path.read_text(encoding="utf-8")
            if "val_b" in text:
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"Unauthorized references to val_b in: {offenders}"


def test_final_eval_val_b_overlap_check_aborts(tmp_path: Path) -> None:
    """Prove final_eval._check_val_b_overlap aborts on missing file, family, or hash overlap."""
    import importlib.util

    spec_mod = importlib.util.spec_from_file_location(
        "final_eval_mod", REPO_ROOT / "experiments" / "final_eval.py"
    )
    assert spec_mod and spec_mod.loader
    final_eval = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(final_eval)

    # Create two synthetic maps (never reads real locked test split)
    splits = generate_splits(
        difficulties=[Difficulty.STATIC_MAZE],
        families_per_difficulty={"train": 2},
        variants_per_family=1,
        size=10,
        master_seed=12345,
    )
    m0, m1 = splits["train"][0], splits["train"][1]

    # Case 1: missing val_b.json -> SystemExit(8)
    with pytest.raises(SystemExit) as exc1:
        final_eval._check_val_b_overlap(tmp_path / "missing", [m1])
    assert exc1.value.code == 8

    # Case 2: disjoint -> returns checked=True with 0 overlap
    vb_disjoint = tmp_path / "disjoint"
    vb_disjoint.mkdir()
    (vb_disjoint / "val_b.json").write_text(json.dumps([m0.to_dict()]), encoding="utf-8")
    res = final_eval._check_val_b_overlap(vb_disjoint, [m1])
    assert res == {"checked": True, "shared_families": 0, "shared_layout_hashes": 0}

    # Case 3: shared family_id (different layout hash via mutated copy) -> SystemExit(8)
    m_same_fam = m1.to_dict()
    m_same_fam["family_id"] = m0.family_id
    vb_fam = tmp_path / "same_fam"
    vb_fam.mkdir()
    (vb_fam / "val_b.json").write_text(json.dumps([m_same_fam]), encoding="utf-8")
    with pytest.raises(SystemExit) as exc3:
        final_eval._check_val_b_overlap(vb_fam, [m0])
    assert exc3.value.code == 8

    # Case 4: shared layout_hash (different family_id) -> SystemExit(8)
    m_same_hash = m0.to_dict()
    m_same_hash["family_id"] = "completely_different_family"
    vb_hash = tmp_path / "same_hash"
    vb_hash.mkdir()
    (vb_hash / "val_b.json").write_text(json.dumps([m_same_hash]), encoding="utf-8")
    with pytest.raises(SystemExit) as exc4:
        final_eval._check_val_b_overlap(vb_hash, [m0])
    assert exc4.value.code == 8


def test_final_eval_lock_file_refuses_rerun(tmp_path: Path) -> None:
    """Prove final_eval refuses rerun on started OR lock file unless overridden."""
    import importlib.util

    spec_mod = importlib.util.spec_from_file_location(
        "final_eval_lock_mod", REPO_ROOT / "experiments" / "final_eval.py"
    )
    assert spec_mod and spec_mod.loader
    final_eval = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(final_eval)

    # Fresh dir passes
    started_path, lock_path = final_eval._check_not_already_run(tmp_path)
    assert not started_path.exists() and not lock_path.exists()

    # final_eval.started alone blocks (exit 9) without override; allowed with override
    started_path.write_text('{"started_at_utc": "now"}\n', encoding="utf-8")
    with pytest.raises(SystemExit) as exc1:
        final_eval._check_not_already_run(tmp_path)
    assert exc1.value.code == 9
    s2, l2 = final_eval._check_not_already_run(tmp_path, override_reason="unit test override")
    assert s2 == started_path and l2 == lock_path

    # Blank override still blocks (exit 9)
    with pytest.raises(SystemExit) as exc_blank:
        final_eval._check_not_already_run(tmp_path, override_reason="   ")
    assert exc_blank.value.code == 9

    # final_eval.lock alone blocks (exit 9) without override; allowed with override
    started_path.unlink()
    lock_path.write_text('{"completed": true}\n', encoding="utf-8")
    with pytest.raises(SystemExit) as exc2:
        final_eval._check_not_already_run(tmp_path)
    assert exc2.value.code == 9
    s3, l3 = final_eval._check_not_already_run(tmp_path, override_reason="second override test")
    assert s3 == started_path and l3 == lock_path


def test_final_eval_checkpoint_manifest_abort(tmp_path: Path) -> None:
    """Prove _verify_checkpoint_manifest passes on exact hashes and aborts on mismatch."""
    import hashlib
    import importlib.util

    spec_mod = importlib.util.spec_from_file_location(
        "final_eval_manifest_mod", REPO_ROOT / "experiments" / "final_eval.py"
    )
    assert spec_mod and spec_mod.loader
    final_eval = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(final_eval)

    files = []
    for i in range(5):
        p = tmp_path / f"m{i}.zip"
        p.write_bytes(f"dummy-model-{i}".encode())
        files.append(p)
    hashes = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = {
        "checkpoints": {
            "bc_n1500": {p.as_posix(): {"sha256": hashes[p.as_posix()]} for p in files}
        },
        "ensemble_members": {p.as_posix(): {"sha256": hashes[p.as_posix()]} for p in files},
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    groups = {"bc_n1500": files}
    assert len(final_eval._verify_checkpoint_manifest(mpath, groups)) == 5

    # Modify one byte of one file -> SystemExit(10)
    orig = files[0].read_bytes()
    files[0].write_bytes(orig + b"X")
    with pytest.raises(SystemExit) as exc:
        final_eval._verify_checkpoint_manifest(mpath, groups)
    assert exc.value.code == 10
    files[0].write_bytes(orig)
    assert len(final_eval._verify_checkpoint_manifest(mpath, groups)) == 5


def test_paired_auroc_diff_bootstrap() -> None:
    """Verify paired AUROC diff bootstrap detects a strictly better ranking signal."""
    import numpy as np

    from atlas.uncertainty import paired_auroc_diff_bootstrap

    y = np.array([0] * 20 + [1] * 20)
    perfect = y.astype(float)
    inverted = 1.0 - y.astype(float)
    d, lo, hi = paired_auroc_diff_bootstrap(y, perfect, inverted, n_bootstrap=500, seed=42)
    assert abs(d - 1.0) < 1e-12
    assert lo > 0.9 and hi <= 1.0 + 1e-12


def test_compute_first_k_signals() -> None:
    """Verify revisits, wall-bumps, backtracks, and truncation strictly over first 10 steps."""
    from atlas.uncertainty import compute_first_k_signals

    # Start (0,0); step 0 RIGHT -> (0,1); step 1 UP bump -> (0,1) [revisit+bump];
    # step 2 UP bump -> (0,1) [revisit+bump, NOT counted as backtrack];
    # step 3 RIGHT -> (0,2); step 4 LEFT backtrack -> (0,1) [revisit+backtrack];
    # steps 5..11 moving away (steps 10..11 ignored by k=10).
    positions = [
        (0, 0),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 2),
        (0, 1),
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 1),
        (5, 1),
        (5, 1),  # step 10 bump -> ignored
        (5, 1),  # step 11 bump -> ignored
    ]
    actions = [3, 0, 0, 3, 2, 1, 1, 1, 1, 1, 0, 0]
    ents = [0.1] * 10 + [9.9, 9.9]
    sigs = compute_first_k_signals(positions, actions, ents, k=10)
    assert sigs["steps_observed"] == 10
    assert sigs["revisits_first10"] == 3
    assert sigs["bumps_first10"] == 2
    assert sigs["backtracks_first10"] == 1
    assert sigs["bumps_backtracks_first10"] == 3
    assert abs(float(sigs["ent_first10"]) - 0.1) < 1e-12
