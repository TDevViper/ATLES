"""Read-only export of test_v2 map IDs within 0.05 distance of train (ids & distances only).

Allowed exception: test_v2 already spent, final_eval.lock exists, output is ids and distances only.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from atlas.env import load_split

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = REPO_ROOT / "data" / "generated" / "splits_v2"
LOCK_PATH = REPO_ROOT / "reports" / "final_eval_test_v2" / "final_eval.lock"
STATS_CSV = REPO_ROOT / "reports" / "final_eval_test_v2" / "test_v2_distance_to_train.csv"
OUT_CSV = REPO_ROOT / "reports" / "test_v2_near_duplicate_ids.csv"
THRESHOLD = 0.05


def main() -> None:
    if not LOCK_PATH.exists():
        raise SystemExit("Refusing to run: final_eval.lock does not exist.")

    train_maps = load_split(SPLIT_DIR, "train")
    test_maps = load_split(SPLIT_DIR, "test_v2")
    tr_grids = np.stack([m.grid for m in train_maps])

    rows: list[tuple[str, float]] = []
    all_dists: list[float] = []
    for m in test_maps:
        d = float((tr_grids != m.grid[None, :, :]).mean(axis=(1, 2)).min())
        all_dists.append(d)
        if d <= THRESHOLD:
            rows.append((m.map_id, d))

    arr = np.asarray(all_dists, dtype=float)
    with STATS_CSV.open("r", encoding="utf-8") as f:
        ref = next(csv.DictReader(f))
    assert len(test_maps) == int(ref["n_test_maps"]), "test map count mismatch"
    assert len(rows) == int(ref["n_within_threshold"]), "near-duplicate count mismatch"
    assert abs(float(arr.min()) - float(ref["min"])) < 1e-12, "min distance mismatch"
    assert abs(float(np.median(arr)) - float(ref["median"])) < 1e-12, "median distance mismatch"
    assert abs(float(arr.max()) - float(ref["max"])) < 1e-12, "max distance mismatch"

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["map_id", "distance_to_nearest_train_map"])
        for mid, d in sorted(rows, key=lambda x: (x[1], x[0])):
            w.writerow([mid, f"{d:.6f}"])


if __name__ == "__main__":
    main()
