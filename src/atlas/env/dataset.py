"""Persistence helpers for fixed train/val/test map splits with leakage checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from atlas.env.types import MapSpec


def verify_no_family_leakage(splits: dict[str, list[MapSpec]]) -> None:
    """Assert that no map_id, family_id, or layout_hash appears in more than one split."""
    seen_families: dict[str, str] = {}
    seen_maps: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}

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

            lh = spec.layout_hash()
            if lh in seen_hashes and seen_hashes[lh] != split_name:
                raise ValueError(
                    f"Layout-hash leakage detected: {lh} ({spec.map_id}) in both "
                    f"'{seen_hashes[lh]}' and '{split_name}'."
                )
            seen_hashes[lh] = split_name


def compute_file_sha256(path: str | Path) -> str:
    """Return hex SHA-256 digest of a file."""
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_cross_split_report(splits: dict[str, list[MapSpec]]) -> dict[str, Any]:
    """Return detailed family, map_id, wall_hash, and layout_hash overlap diagnostics."""
    family_sets = {k: {m.family_id for m in v} for k, v in splits.items()}
    hash_sets = {k: {m.layout_hash() for m in v} for k, v in splits.items()}
    wall_sets = {k: {m.wall_hash() for m in v} for k, v in splits.items()}
    names = list(splits.keys())
    pair_checks: dict[str, dict[str, int]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pair_checks[f"{a}_vs_{b}"] = {
                "shared_families": len(family_sets[a] & family_sets[b]),
                "shared_layout_hashes": len(hash_sets[a] & hash_sets[b]),
                "shared_wall_hashes": len(wall_sets[a] & wall_sets[b]),
            }
    return {
        "counts": {k: len(v) for k, v in splits.items()},
        "unique_families": {k: len(family_sets[k]) for k in names},
        "unique_layout_hashes": {k: len(hash_sets[k]) for k in names},
        "pairwise_overlaps": pair_checks,
    }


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
