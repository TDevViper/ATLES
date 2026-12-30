"""Synthetic benchmark for corner-marker detection and rectification (NO real photos)."""

from __future__ import annotations

import json
import math

import numpy as np

from atlas.vision.photo_pipeline import (
    detect_corner_markers_and_rectify,
    render_synthetic_a4_sheet_photo,
)


def main() -> None:
    cases = [
        (
            "normal_light",
            {"brightness": 0.96, "gradient": 0.14, "blur_radius": 0.4, "noise_std": 0.015},
        ),
        (
            "dim_light",
            {"brightness": 0.42, "gradient": 0.28, "blur_radius": 0.9, "noise_std": 0.025},
        ),
        (
            "heavy_tilt_dim",
            {"brightness": 0.36, "gradient": 0.35, "blur_radius": 1.0, "noise_std": 0.03},
        ),
    ]
    report: dict = {"data_label": "synthetic A4 sheet photos (no real data)", "conditions": {}}
    for cond_name, params in cases:
        corner_errs: list[float] = []
        max_corner_errs: list[float] = []
        failures = 0
        n_trials = 10
        for i in range(n_trials):
            rng = np.random.default_rng(7000 + i * 31 + hash(cond_name) % 97)
            rot = float(rng.uniform(-15.0, 15.0))
            persp = float(rng.uniform(0.015, 0.045))
            img, true_grid = render_synthetic_a4_sheet_photo(
                rng=rng,
                rotation_deg=rot,
                perspective_frac=persp,
                **params,
            )
            try:
                cells, _markers, pred_grid = detect_corner_markers_and_rectify(
                    img, grid_height=10, grid_width=10, cell_px=48
                )
                assert cells.shape == (100, 1, 48, 48)
                errs = [
                    math.hypot(px - tx, py - ty)
                    for (px, py), (tx, ty) in zip(pred_grid, true_grid, strict=True)
                ]
                corner_errs.extend(errs)
                max_corner_errs.append(float(max(errs)))
            except Exception:
                failures += 1
        arr = np.asarray(corner_errs, dtype=float)
        marr = np.asarray(max_corner_errs, dtype=float)
        report["conditions"][cond_name] = {
            "n_trials": n_trials,
            "n_detected": n_trials - failures,
            "n_failed": failures,
            "corner_err_px_mean": float(arr.mean()) if len(arr) else None,
            "corner_err_px_median": float(np.median(arr)) if len(arr) else None,
            "corner_err_px_p95": float(np.quantile(arr, 0.95)) if len(arr) else None,
            "corner_err_px_max": float(arr.max()) if len(arr) else None,
            "board_max_corner_err_px_mean": float(marr.mean()) if len(marr) else None,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
