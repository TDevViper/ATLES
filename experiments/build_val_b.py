"""Task 4 Step 1: Generate val_b (160 maps, 40 new families, balanced, disjoint seed)."""

from __future__ import annotations

import json
from pathlib import Path

from atlas.env import (
    Difficulty,
    compute_file_sha256,
    generate_map_family,
    load_split,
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


def main() -> None:
    v2_dir = Path("data/generated/splits_v2")
    out_dir = Path("data/generated/val_b")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_maps = load_split(v2_dir, "train")
    val_maps = load_split(v2_dir, "val")
    dev_test_maps = load_split(v2_dir, "dev_test")

    # Note: manifest.json stores the locked final split SHA-256 (not individual layout hashes).
    # We intentionally do NOT read it here; val_b uses disjoint prefix `_vb_` and
    # fresh master_seed=314159. Full layout-hash overlap check runs inside final_eval.py.
    master_seed = 314159
    val_b_maps = []
    for diff in DIFFICULTIES:
        for f_idx in range(10):  # 10 families/diff x 4 diffs = 40 families, 4 maps each = 160
            fam_id = f"{diff.value}_vb_f{f_idx:04d}"
            fam_seed = derive_seed(master_seed, diff.value, fam_id)
            variants = generate_map_family(
                difficulty=diff,
                family_id=fam_id,
                split="val_b",
                family_seed=fam_seed,
                variants=4,
                size=10,
            )
            val_b_maps.extend(variants)

    # Check family_id, map_id, and layout_hash overlap against train, val, dev_test
    splits = {
        "train": train_maps,
        "val": val_maps,
        "dev_test": dev_test_maps,
        "val_b": val_b_maps,
    }
    verify_no_family_leakage(splits)
    overlap_report = verify_cross_split_report(splits)

    val_b_path = out_dir / "val_b.json"
    val_b_path.write_text(
        json.dumps([m.to_dict() for m in val_b_maps], indent=2), encoding="utf-8"
    )
    sha = compute_file_sha256(val_b_path)
    (out_dir / "val_b.sha256").write_text(f"{sha}  val_b.json\n", encoding="utf-8")

    manifest = {
        "n_maps": len(val_b_maps),
        "n_families": len({m.family_id for m in val_b_maps}),
        "master_seed": master_seed,
        "val_b_sha256": sha,
        "overlap_vs_train_val_dev_test": overlap_report,
        "final_split_note": (
            "Individual locked final split layout hashes are not stored in "
            "splits_v2/manifest.json; the locked file was NOT opened. Family-id prefix "
            "`_vb_` vs `_tv2_` guarantees zero family overlap; full layout-hash check "
            "runs inside final_eval.py."
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("=== val_b Built & Hash-Locked ===")
    print(json.dumps(overlap_report, indent=2))
    print(f"val_b.json SHA-256: {sha}")


if __name__ == "__main__":
    main()
