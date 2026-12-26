"""Corner-marker detection and rectification for real hand-drawn sheet photos.

Matches the exact geometry printed by `experiments/build_real_drawing_sheets.py`
in normalized page coordinates [0, 1] x [0, 1] (origin at bottom-left in matplotlib,
converted to top-left image coordinates inside this module):
- Grid box: x in [0.15, 0.85], y_img in [0.28, 0.78] (width=0.70, height=0.50).
- 4 solid black square markers of size mk=0.032 offset by gap=0.015 outside each corner.

Implemented in pure numpy + scipy + PIL (no OpenCV dependency).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import find_objects, label, uniform_filter

from atlas.vision.synthetic import find_perspective_coeffs, rectify_and_crop_cells

# Normalized A4 geometry (top-left origin: y_img = 1 - y_mpl)
GRID_X0 = 0.15
GRID_X1 = 0.85
GRID_Y0_IMG = 1.0 - (0.22 + 0.50)  # 0.28
GRID_Y1_IMG = 1.0 - 0.22  # 0.78
MARKER_SIZE = 0.032
MARKER_GAP = 0.015

# Exact centers of the 4 printed corner squares in normalized top-left image coords
MARKER_CENTERS_NORM: tuple[tuple[float, float], ...] = (
    (GRID_X0 - MARKER_GAP - MARKER_SIZE * 0.5, GRID_Y0_IMG - MARKER_GAP - MARKER_SIZE * 0.5),  # TL
    (GRID_X1 + MARKER_GAP + MARKER_SIZE * 0.5, GRID_Y0_IMG - MARKER_GAP - MARKER_SIZE * 0.5),  # TR
    (GRID_X1 + MARKER_GAP + MARKER_SIZE * 0.5, GRID_Y1_IMG + MARKER_GAP + MARKER_SIZE * 0.5),  # BR
    (GRID_X0 - MARKER_GAP - MARKER_SIZE * 0.5, GRID_Y1_IMG + MARKER_GAP + MARKER_SIZE * 0.5),  # BL
)

GRID_CORNERS_NORM: tuple[tuple[float, float], ...] = (
    (GRID_X0, GRID_Y0_IMG),  # TL
    (GRID_X1, GRID_Y0_IMG),  # TR
    (GRID_X1, GRID_Y1_IMG),  # BR
    (GRID_X0, GRID_Y1_IMG),  # BL
)


def _apply_pil_homography(
    coeffs: tuple[float, ...],
    pt: tuple[float, float],
) -> tuple[float, float]:
    a, b, c, d, e, f, g, h = coeffs
    x, y = pt
    denom = g * x + h * y + 1.0
    return ((a * x + b * y + c) / denom, (d * x + e * y + f) / denom)


def detect_corner_markers(
    img: Image.Image,
    *,
    block_frac: float = 0.14,
    dark_offset: float = 0.18,
) -> list[tuple[float, float]]:
    """Detect the 4 solid black corner square marker centroids (TL, TR, BR, BL) in pixels.

    Uses adaptive local-mean thresholding so uneven or dim lighting still isolates markers.
    """
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    ih, iw = gray.shape
    win = max(15, int(round(min(ih, iw) * block_frac)) | 1)
    local_mean = uniform_filter(gray, size=win, mode="nearest")
    # Dark relative to local background (handles dim lighting + smooth gradients)
    thresh = np.maximum(0.05, local_mean - dark_offset * np.clip(local_mean, 0.25, 1.0))
    binary = gray < thresh

    labeled, n_comp = label(binary)
    img_area = float(ih * iw)
    min_area = img_area * 0.00018
    max_area = img_area * 0.025

    cands: list[tuple[float, float, float, float]] = []  # (cx, cy, area, fill)
    for cid, sl in enumerate(find_objects(labeled), start=1):
        if sl is None:
            continue
        ys_sl, xs_sl = sl
        bw = float(xs_sl.stop - xs_sl.start)
        bh = float(ys_sl.stop - ys_sl.start)
        if bw * bh < min_area:
            continue
        aspect = bw / max(1.0, bh)
        if aspect < 0.45 or aspect > 2.2:
            continue
        sub = labeled[sl] == cid
        area = float(sub.sum())
        if area < min_area or area > max_area:
            continue
        fill = area / (bw * bh)
        if fill < 0.55:
            continue
        ys_local, xs_local = np.nonzero(sub)
        cands.append(
            (float(xs_local.mean() + xs_sl.start), float(ys_local.mean() + ys_sl.start), area, fill)
        )

    if len(cands) < 4:
        raise ValueError(f"Detected only {len(cands)} solid corner-marker candidates (need 4).")

    # Pick the 4 corner-most solid square candidates (TL, TR, BR, BL)
    pts = np.asarray([[c[0], c[1]] for c in cands], dtype=np.float64)
    # Use extreme projections after scoring by proximity to each image corner
    corners_img = [
        (0.0, 0.0),
        (float(iw), 0.0),
        (float(iw), float(ih)),
        (0.0, float(ih)),
    ]
    used: set[int] = set()
    chosen: list[tuple[float, float]] = []
    for cx0, cy0 in corners_img:
        best_i = -1
        best_score = float("inf")
        for i, (x, y, _area, fill) in enumerate(cands):
            if i in used:
                continue
            dist = math.hypot(x - cx0, y - cy0)
            # Slightly prefer denser solid squares when distances are close
            score = dist / max(0.6, fill)
            if score < best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            raise ValueError("Could not assign 4 distinct corner markers.")
        used.add(best_i)
        chosen.append((float(pts[best_i, 0]), float(pts[best_i, 1])))
    return chosen


def marker_centers_to_grid_corners(
    marker_centers_px: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Map detected (TL, TR, BR, BL) marker centers to exact printed grid outer corners."""
    coeffs = find_perspective_coeffs(MARKER_CENTERS_NORM, marker_centers_px)
    return [_apply_pil_homography(coeffs, pt) for pt in GRID_CORNERS_NORM]


def detect_corner_markers_and_rectify(
    img: Image.Image,
    *,
    grid_height: int = 10,
    grid_width: int = 10,
    cell_px: int = 48,
) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
    """Full real-photo rectification: detect 4 corner markers -> grid corners -> (H*W,1,C,C)."""
    markers_px = detect_corner_markers(img)
    grid_corners_px = marker_centers_to_grid_corners(markers_px)
    cells = rectify_and_crop_cells(img, grid_corners_px, grid_height, grid_width, cell_px=cell_px)
    return cells, markers_px, grid_corners_px


def render_synthetic_a4_sheet_photo(
    *,
    width: int = 827,
    height: int = 1169,
    rng: np.random.Generator,
    rotation_deg: float = 0.0,
    perspective_frac: float = 0.03,
    brightness: float = 1.0,
    gradient: float = 0.15,
    blur_radius: float = 0.5,
    noise_std: float = 0.02,
) -> tuple[Image.Image, list[tuple[float, float]]]:
    """Render a synthetic A4 sheet photo matching printed markers; returns (img, true_grid_px)."""
    from PIL import ImageFilter

    base = Image.new("L", (width, height), color=242)
    draw = ImageDraw.Draw(base)
    # Draw 4 solid black corner alignment squares
    for mx_c, my_c in MARKER_CENTERS_NORM:
        x0 = (mx_c - MARKER_SIZE * 0.5) * width
        x1 = (mx_c + MARKER_SIZE * 0.5) * width
        y0 = (my_c - MARKER_SIZE * 0.5) * height
        y1 = (my_c + MARKER_SIZE * 0.5) * height
        draw.rectangle([x0, y0, x1, y1], fill=18)

    # Draw 10x10 grid lines
    gx0, gx1 = GRID_X0 * width, GRID_X1 * width
    gy0, gy1 = GRID_Y0_IMG * height, GRID_Y1_IMG * height
    for r in range(11):
        y = gy0 + r * (gy1 - gy0) / 10.0
        draw.line([(gx0, y), (gx1, y)], fill=40, width=2 if r in (0, 10) else 1)
    for c in range(11):
        x = gx0 + c * (gx1 - gx0) / 10.0
        draw.line([(x, gy0), (x, gy1)], fill=40, width=2 if c in (0, 10) else 1)

    # Apply rotation + perspective around image center
    src_quad = [
        (0.0, 0.0),
        (float(width), 0.0),
        (float(width), float(height)),
        (0.0, float(height)),
    ]
    rad = math.radians(rotation_deg)
    cx, cy = width * 0.5, height * 0.5
    dst_quad: list[tuple[float, float]] = []
    jit = min(width, height) * perspective_frac
    for sx, sy in src_quad:
        dx, dy = sx - cx, sy - cy
        rx = cx + dx * math.cos(rad) - dy * math.sin(rad)
        ry = cy + dx * math.sin(rad) + dy * math.cos(rad)
        dst_quad.append((rx + float(rng.uniform(-jit, jit)), ry + float(rng.uniform(-jit, jit))))

    # Scale slightly inward so corner markers never clip out of frame under rotation
    shrink = 0.80
    dst_quad = [(cx + (x - cx) * shrink, cy + (y - cy) * shrink) for x, y in dst_quad]

    # Forward map src -> dst for ground-truth corner coords; inverse map dst -> src for PIL
    inv_coeffs = find_perspective_coeffs(dst_quad, src_quad)
    fwd_coeffs = find_perspective_coeffs(src_quad, dst_quad)
    img = base.transform(
        (width, height),
        Image.Transform.PERSPECTIVE,
        inv_coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=180,
    )
    if blur_radius > 0.0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    yy = np.linspace(-0.5, 0.5, height, dtype=np.float32)[:, None]
    xx = np.linspace(-0.5, 0.5, width, dtype=np.float32)[None, :]
    light = brightness * (1.0 + gradient * xx - 0.5 * gradient * yy)
    noise = rng.normal(0.0, noise_std, (height, width)).astype(np.float32)
    arr = np.clip(arr * light + noise, 0.0, 1.0)
    out_img = Image.fromarray((arr * 255.0).astype(np.uint8), mode="L")

    true_grid_px = [
        _apply_pil_homography(fwd_coeffs, (nx * width, ny * height)) for nx, ny in GRID_CORNERS_NORM
    ]
    return out_img, true_grid_px
