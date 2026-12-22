"""Build frozen splits_v2: 1,600 train maps (320 families), frozen val, dev_test, and test_v2.

This script ONLY creates and hash-verifies the split files. It performs no model training
or evaluation. Only `experiments/final_eval.py` is permitted to load `test_v2.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atlas.env import (
    CellType,
    Difficulty,
    MapSpec,
    compute_file_sha256,
    generate_map_family,
    load_split,
    save_splits,
    solve_expert,
    verify_cross_split_report,
    verify_no_family_leakage,
)
from atlas.utils.seeding import derive_seed

DIFFICULTIES = [
    Difficulty.STATIC_MAZE,
    Difficulty.KEYS_DOORS,
    Difficulty.TRAPS,
    Difficulty.MOVING_HAZARDS,
]


def _add_alt_start_variant(
    base: MapSpec,
    variant_idx: int,
    seed: int,
    used_starts: set[tuple[int, int]],
    forbidden_hashes: set[str],
    max_tries: int = 30,
) -> MapSpec | None:
    """Create a solvable variant sharing the exact same wall/feature layout with a new start."""
    rng = np.random.default_rng(seed)
    hazard_cells = {hz.path[hz.start_index] for hz in base.hazards}
    candidates = [
        (r, c)
        for r in range(1, base.height - 1)
        for c in range(1, base.width - 1)
        if base.grid[r, c] == CellType.EMPTY
        and (r, c) != base.goal
        and (r, c) not in used_starts
        and (r, c) not in hazard_cells
    ]
    if not candidates:
        return None
    rng.shuffle(candidates)

    for pos in candidates[:max_tries]:
        cand = MapSpec(
            map_id=f"{base.difficulty.value}_{base.split}_{base.family_id}_v{variant_idx:02d}",
            family_id=base.family_id,
            archetype=base.archetype,
            difficulty=base.difficulty,
            grid=base.grid,
            start=pos,
            goal=base.goal,
            hazards=base.hazards,
            split=base.split,
            seed=seed,
        )
        if cand.layout_hash() in forbidden_hashes:
            continue
        res = solve_expert(cand, avoid_traps=True)
        if not res.solvable or res.cost is None or res.cost < 2:
            continue
        if base.difficulty == Difficulty.KEYS_DOORS and not res.requires_key:
            continue
        return MapSpec(
            map_id=cand.map_id,
            family_id=cand.family_id,
            archetype=cand.archetype,
            difficulty=cand.difficulty,
            grid=cand.grid,
            start=cand.start,
            goal=cand.goal,
            hazards=cand.hazards,
            split=cand.split,
            seed=cand.seed,
            astar_steps=res.cost,
            metadata={
                "astar_nodes_expanded": res.nodes_expanded,
                "astar_planner": res.planner,
                "requires_key": res.requires_key,
                "alt_start_from": base.map_id,
            },
        )
    return None


def _rename_split(maps: list[MapSpec], new_split: str) -> list[MapSpec]:
    return [
        MapSpec(
            map_id=m.map_id.replace(f"_{m.split}_", f"_{new_split}_", 1),
            family_id=m.family_id,
            archetype=m.archetype,
            difficulty=m.difficulty,
            grid=m.grid,
            start=m.start,
            goal=m.goal,
            hazards=m.hazards,
            split=new_split,
            seed=m.seed,
            astar_steps=m.astar_steps,
            metadata=m.metadata,
        )
        for m in maps
    ]


def main() -> None:
    v1_dir = Path("data/generated/splits_v1")
    out_dir = Path("data/generated/splits_v2")

    # 1. Keep val frozen and rename v1 test -> dev_test.
    val_maps = load_split(v1_dir, "val")
    dev_test_maps = _rename_split(load_split(v1_dir, "test"), "dev_test")

    forbidden_hashes: set[str] = {m.layout_hash() for m in val_maps + dev_test_maps}
    forbidden_families: set[str] = {m.family_id for m in val_maps + dev_test_maps}

    # 2. Expanded train pool: 80 families/diff x 4 diffs = 320 families; 5 maps/family = 1,600 maps
    #    (3 base layout variants + 2 alternate start positions from the same family skeleton).
    train_master_seed = 42000
    train_maps: list[MapSpec] = []
    for diff in DIFFICULTIES:
        for f_idx in range(80):
            fam_id = f"{diff.value}_tr2_f{f_idx:04d}"
            assert fam_id not in forbidden_families
            fam_seed = derive_seed(train_master_seed, diff.value, fam_id)
            base_variants = generate_map_family(
                difficulty=diff,
                family_id=fam_id,
                split="train",
                family_seed=fam_seed,
                variants=3,
                size=10,
            )
            # Track hashes & starts inside this family
            used_starts_by_base = {m.map_id: {m.start} for m in base_variants}
            fam_maps: list[MapSpec] = list(base_variants)
            for m in base_variants:
                forbidden_hashes.add(m.layout_hash())

            # Add 2 alternate start positions (total 5 maps per family -> 1,600 maps!)
            next_v = len(fam_maps)
            for slot in range(2):
                anchor = base_variants[slot % len(base_variants)]
                alt_seed = derive_seed(fam_seed, "alt_start", next_v)
                alt = _add_alt_start_variant(
                    anchor,
                    variant_idx=next_v,
                    seed=alt_seed,
                    used_starts=used_starts_by_base[anchor.map_id],
                    forbidden_hashes=forbidden_hashes,
                )
                if alt is not None:
                    used_starts_by_base[anchor.map_id].add(alt.start)
                    forbidden_hashes.add(alt.layout_hash())
                    fam_maps.append(alt)
                    next_v += 1
                else:
                    # Fallback: generate one additional distinct variant in the same family.
                    extra = generate_map_family(
                        difficulty=diff,
                        family_id=fam_id,
                        split="train",
                        family_seed=derive_seed(fam_seed, "extra_var", next_v),
                        variants=1,
                        size=10,
                    )[0]
                    renamed = MapSpec(
                        map_id=f"{diff.value}_train_{fam_id}_v{next_v:02d}",
                        family_id=fam_id,
                        archetype=extra.archetype,
                        difficulty=diff,
                        grid=extra.grid,
                        start=extra.start,
                        goal=extra.goal,
                        hazards=extra.hazards,
                        split="train",
                        seed=extra.seed,
                        astar_steps=extra.astar_steps,
                        metadata=extra.metadata,
                    )
                    forbidden_hashes.add(renamed.layout_hash())
                    fam_maps.append(renamed)
                    next_v += 1

            train_maps.extend(fam_maps)

    # 3. Fresh locked test_v2: 20 new families/diff x 4 diffs = 80 families, 4 maps each (320).
    test_v2_master_seed = 90909
    test_v2_maps: list[MapSpec] = []
    for diff in DIFFICULTIES:
        for f_idx in range(20):
            fam_id = f"{diff.value}_tv2_f{f_idx:04d}"
            assert fam_id not in forbidden_families
            fam_seed = derive_seed(test_v2_master_seed, diff.value, fam_id)
            variants = generate_map_family(
                difficulty=diff,
                family_id=fam_id,
                split="test_v2",
                family_seed=fam_seed,
                variants=4,
                size=10,
            )
            test_v2_maps.extend(variants)

    all_splits = {
        "train": train_maps,
        "val": val_maps,
        "dev_test": dev_test_maps,
        "test_v2": test_v2_maps,
    }

    # Verify zero family_id, map_id, AND layout_hash leakage across ALL 4 splits!
    verify_no_family_leakage(all_splits)
    report = verify_cross_split_report(all_splits)

    save_splits(
        all_splits,
        out_dir,
        metadata={
            "train_master_seed": train_master_seed,
            "test_v2_master_seed": test_v2_master_seed,
            "val_source": "splits_v1/val.json (frozen unchanged)",
            "dev_test_source": "splits_v1/test.json (renamed dev_test)",
        },
    )

    test_v2_sha = compute_file_sha256(out_dir / "test_v2.json")
    (out_dir / "test_v2.sha256").write_text(f"{test_v2_sha}  test_v2.json\n", encoding="utf-8")

    # Augment manifest with cross-split overlap report and SHA-256
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["test_v2_sha256"] = test_v2_sha
    manifest["leakage_report"] = report
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== splits_v2 Built & Verified ===")
    print(json.dumps(report, indent=2))
    print(f"test_v2.json SHA-256: {test_v2_sha}")


if __name__ == "__main__":
    main()
