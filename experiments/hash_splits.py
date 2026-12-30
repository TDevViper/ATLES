"""One-time read-only helper: export opaque {split, family_id, layout_hash} across all 5 splits.

Reads train, val, dev_test, selection holdout, and the locked final split strictly to compute
opaque layout hashes for collision-checking new real-drawing sheets.
Does NOT print, log, or save grid contents, positions, or any map details.
Does NOT run any model or rollout. Note: final_eval.lock already exists.
"""

from __future__ import annotations

import json
from pathlib import Path

from atlas.env import load_split
from atlas.env.types import MapSpec


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    v2_dir = repo_root / "data" / "generated" / "splits_v2"
    vb_path = repo_root / "data" / "generated" / "val_b" / "val_b.json"
    out_path = repo_root / "data" / "generated" / "layout_hashes_all_splits.json"

    records: list[dict[str, str]] = []
    counts: dict[str, int] = {}

    for split_name in ("train", "val", "dev_test", "test_v2"):
        maps = load_split(v2_dir, split_name)
        counts[split_name] = len(maps)
        for m in maps:
            records.append(
                {
                    "split": split_name,
                    "family_id": m.family_id,
                    "layout_hash": m.layout_hash(),
                }
            )

    raw_vb = json.loads(vb_path.read_text(encoding="utf-8"))
    counts["val_b"] = len(raw_vb)
    for item in raw_vb:
        m = MapSpec.from_dict(item)
        records.append(
            {
                "split": "val_b",
                "family_id": m.family_id,
                "layout_hash": m.layout_hash(),
            }
        )

    payload = {"counts": counts, "records": records}
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    # Print ONLY aggregate counts — zero map details
    print(f"Wrote {len(records)} opaque hash records to {out_path}: {counts}")


if __name__ == "__main__":
    main()
