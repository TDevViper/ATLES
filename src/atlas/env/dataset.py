"""Persistence helpers for fixed train/val/test map splits with leakage checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from atlas.env.types import MapSpec


def verify_no_family_leakage(splits: dict[str, list[MapSpec]]) -> None:
    """Assert that no map_id or family_id appears in more than one split."""
    seen_families: dict[str, str] = {}
    seen_maps: dict[str, str] = {}

    for split_name, maps in splits.items():
        for spec in maps:
            if spec.family_id in seen_families and seen_families[spec.family_id] != split_name:
                raise ValueError(
                    f"Family leakage detected: {spec.family_id} in both "
                    f"'{seen_families[spec.family_id]}' and '{split_name}'."
                )
            seen_families[spec.family_id] = split_name

            if spec.map_id in seen_maps:
                raise ValueError(f"Duplicate map_id detected: {spec.map_id}")
            seen_maps[spec.map_id] = split_name


def save_splits(
    splits: dict[str, list[MapSpec]],
    output_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Verify leakage-freedom and save each split as a JSON file."""
    verify_no_family_leakage(splits)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "splits": {name: len(maps) for name, maps in splits.items()},
        "unique_families": {
            name: len({m.family_id for m in maps}) for name, maps in splits.items()
        },
        "metadata": metadata or {},
    }

    for split_name, maps in splits.items():
        payload = [m.to_dict() for m in maps]
        (out / f"{split_name}.json").write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    (out / "manifest.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return out


def load_split(split_dir: str | Path, split_name: str) -> list[MapSpec]:
    """Load a single saved split JSON file into MapSpec objects."""
    path = Path(split_dir) / f"{split_name}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [MapSpec.from_dict(item) for item in raw]
