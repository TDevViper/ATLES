"""Frozen real-drawing loader enforcing strict person-level finetune vs test separation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from atlas.vision.synthetic import rectify_and_crop_cells

FINETUNE_DRAWER_IDS: tuple[str, ...] = ("d01", "d02", "d03", "d04")
TEST_DRAWER_IDS: tuple[str, ...] = ("d05", "d06", "d07", "d08", "d09", "d10")


@dataclass(frozen=True)
class RealDrawingSample:
    """One real hand-drawn grid photo/scan with mandatory drawer_id and split."""

    image_path: Path
    drawer_id: str
    split: str  # "finetune" | "test"
    grid_height: int
    grid_width: int
    labels: np.ndarray  # shape (H, W), int64 SketchClass IDs
    corners_px: tuple[tuple[float, float], ...]  # (TL, TR, BR, BL)


def verify_drawer_split_disjoint(samples: list[RealDrawingSample]) -> None:
    """Fail immediately if any drawer_id appears in both 'finetune' and 'test'."""
    ft_drawers = {s.drawer_id for s in samples if s.split == "finetune"}
    te_drawers = {s.drawer_id for s in samples if s.split == "test"}
    overlap = ft_drawers & te_drawers
    if overlap:
        raise ValueError(
            f"Person-split leakage detected! drawer_id(s) in both finetune and test: "
            f"{sorted(overlap)}"
        )


def _parse_manifest(real_dir: Path) -> list[RealDrawingSample]:
    manifest_path = real_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = raw.get("drawings", raw if isinstance(raw, list) else [])
    samples: list[RealDrawingSample] = []
    for item in entries:
        drawer_id = str(item.get("drawer_id", "")).strip()
        if not drawer_id:
            raise ValueError(f"Real drawing entry missing mandatory drawer_id: {item}")
        split = str(item.get("split", "")).strip()
        if split not in ("finetune", "test"):
            raise ValueError(
                f"Invalid split '{split}' for {item.get('image_path')}; expected 'finetune'|'test'."
            )
        img_path = real_dir / str(item["image_path"])
        h = int(item["grid_height"])
        w = int(item["grid_width"])
        labels = np.asarray(item["labels"], dtype=np.int64)
        if labels.shape != (h, w):
            raise ValueError(
                f"Label shape mismatch for {img_path}: got {labels.shape}, expected {(h, w)}"
            )
        if "corners_px" in item and item["corners_px"] is not None:
            corners = tuple((float(p[0]), float(p[1])) for p in item["corners_px"])
            if len(corners) != 4:
                raise ValueError(f"corners_px must have 4 points for {img_path}")
        else:
            with Image.open(img_path) as im:
                iw, ih = im.size
            corners = ((0.0, 0.0), (float(iw), 0.0), (float(iw), float(ih)), (0.0, float(ih)))
        samples.append(
            RealDrawingSample(
                image_path=img_path,
                drawer_id=drawer_id,
                split=split,
                grid_height=h,
                grid_width=w,
                labels=labels,
                corners_px=corners,
            )
        )
    verify_drawer_split_disjoint(samples)
    return samples


def load_real_drawings(
    real_dir: str | Path = "data/real_drawings",
    *,
    split: str,
) -> list[RealDrawingSample]:
    """Load real drawings for exactly ONE split ('finetune' or 'test')."""
    if split not in ("finetune", "test"):
        raise ValueError(f"split must be 'finetune' or 'test', got '{split}'")
    all_samples = _parse_manifest(Path(real_dir))
    return [s for s in all_samples if s.split == split]


def guard_no_test_drawers_in_training(samples: list[RealDrawingSample]) -> None:
    """Hard guard refusing ANY test-drawer image (d05-d10 or split='test') in training/tuning."""
    offenders = [
        f"{s.drawer_id}:{s.image_path.name}"
        for s in samples
        if s.split == "test" or s.drawer_id in TEST_DRAWER_IDS
    ]
    if offenders:
        raise ValueError(
            f"BLOCKED: test-drawer images are strictly forbidden in training/tuning: {offenders}"
        )


def load_real_drawings_for_finetuning(
    real_dir: str | Path = "data/real_drawings",
) -> list[RealDrawingSample]:
    """Training/tuning entrypoint: strictly returns ONLY 'finetune' drawers (never d05-d10)."""
    samples = load_real_drawings(real_dir, split="finetune")
    guard_no_test_drawers_in_training(samples)
    return samples


def real_drawing_to_cells(
    sample: RealDrawingSample,
    *,
    cell_px: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Rectify one real drawing image into (H*W, 1, cell_px, cell_px) cells and labels."""
    with Image.open(sample.image_path) as im:
        cells = rectify_and_crop_cells(
            im,
            sample.corners_px,
            sample.grid_height,
            sample.grid_width,
            cell_px=cell_px,
        )
    return cells, sample.labels.reshape(-1)
