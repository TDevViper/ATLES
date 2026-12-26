"""Verify all expected real hand-drawn sheet photos exist in data/real_drawings/.

Fixed sheet assignment (matches experiments/build_real_drawing_sheets.py):
- finetune drawers d01..d04 (16 sheets): {sheet_id}_normal.jpg (16 photos)
- test drawers     d05..d10 (24 sheets): {sheet_id}_normal.jpg & {sheet_id}_dim.jpg (48 photos)
Total expected: 64 JPEG photos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FINETUNE_DRAWERS: tuple[str, ...] = ("d01", "d02", "d03", "d04")
TEST_DRAWERS: tuple[str, ...] = ("d05", "d06", "d07", "d08", "d09", "d10")
DIFFICULTIES: tuple[str, ...] = ("static_maze", "traps", "keys_doors", "moving_hazards")


def expected_photo_names() -> list[str]:
    names: list[str] = []
    for d in FINETUNE_DRAWERS:
        for diff in DIFFICULTIES:
            names.append(f"{d}_{diff}_normal.jpg")
    for d in TEST_DRAWERS:
        for diff in DIFFICULTIES:
            names.append(f"{d}_{diff}_normal.jpg")
            names.append(f"{d}_{diff}_dim.jpg")
    return names


def check_photos(photo_dir: Path) -> dict:
    expected = expected_photo_names()
    found: list[str] = []
    missing: list[str] = []
    alt_ext_hits: dict[str, str] = {}
    for name in expected:
        p = photo_dir / name
        if p.is_file():
            found.append(name)
            continue
        stem = p.stem
        alt = None
        for ext in (".jpeg", ".JPG", ".JPEG", ".png", ".PNG"):
            cand = photo_dir / (stem + ext)
            if cand.is_file():
                alt = cand.name
                break
        if alt is not None:
            alt_ext_hits[name] = alt
        missing.append(name)
    return {
        "photo_dir": str(photo_dir),
        "n_expected": len(expected),
        "n_found": len(found),
        "n_missing": len(missing),
        "complete": len(missing) == 0,
        "found": found,
        "missing": missing,
        "alternate_extensions_found": alt_ext_hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check expected sheet_id_{normal,dim}.jpg files.")
    parser.add_argument("--dir", type=Path, default=Path("data/real_drawings"))
    args = parser.parse_args()
    res = check_photos(args.dir)
    print(json.dumps(res, indent=2))
    if not res["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
