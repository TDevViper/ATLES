"""On-the-fly synthetic hand-drawn grid sketch generator (PIL + numpy + scipy).

Zero image files are written to disk. Uses only PIL/numpy/scipy so identical rendering
and perspective rectification run on both macOS CPU and Colab CUDA VMs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

from atlas.env.types import MapSpec
from atlas.vision.schema import (
    REJECTION_SUBTYPES,
    SketchClass,
    map_spec_to_label_grid,
)


def find_perspective_coeffs(
    dst_pts: Sequence[tuple[float, float]],
    src_pts: Sequence[tuple[float, float]],
) -> tuple[float, ...]:
    """Solve 8-parameter perspective transform mapping dst pixels -> src pixels for PIL."""
    matrix = []
    for (dx, dy), (sx, sy) in zip(dst_pts, src_pts, strict=True):
        matrix.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        matrix.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(src_pts, dtype=np.float64).reshape(8)
    coeffs = np.linalg.solve(a, b)
    return tuple(float(x) for x in coeffs)


def _wobbly_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    rng: np.random.Generator,
    *,
    color: int,
    width: int,
    wobble: float = 1.4,
    segments: int = 6,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy) + 1e-6
    nx, ny = -dy / length, dx / length
    pts = []
    for i in range(segments + 1):
        t = i / segments
        jitter = rng.normal(0.0, wobble) if 0 < i < segments else rng.normal(0.0, wobble * 0.3)
        pts.append((x0 + t * dx + nx * jitter, y0 + t * dy + ny * jitter))
    draw.line(pts, fill=color, width=width, joint="curve")


def _wobbly_polyline(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[tuple[float, float]],
    rng: np.random.Generator,
    *,
    color: int,
    width: int,
    wobble: float = 1.2,
) -> None:
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        _wobbly_line(draw, a, b, rng, color=color, width=width, wobble=wobble, segments=4)


def _draw_symbol(
    canvas: Image.Image,
    cls: int,
    x0: float,
    y0: float,
    size: float,
    rng: np.random.Generator,
    *,
    ink: int,
    stroke_w: int,
    wobble: float,
) -> None:
    draw = ImageDraw.Draw(canvas)
    pad = size * rng.uniform(0.16, 0.24)
    sx, sy = x0 + pad, y0 + pad
    sw = size - 2 * pad
    cx, cy = x0 + size * 0.5, y0 + size * 0.5
    ox, oy = rng.uniform(-0.04, 0.04) * size, rng.uniform(-0.04, 0.04) * size
    sx += ox
    sy += oy
    cx += ox
    cy += oy

    if cls == SketchClass.EMPTY:
        # Occasional tiny stray fleck
        if rng.random() < 0.25:
            px = rng.uniform(x0 + 4, x0 + size - 4)
            py = rng.uniform(y0 + 4, y0 + size - 4)
            draw.ellipse([px - 1, py - 1, px + 1, py + 1], fill=min(220, ink + 70))
        return

    if cls == SketchClass.WALL:
        style = int(rng.integers(0, 3))
        if style == 0:
            # Dense diagonal hatching
            step = max(4.0, sw / rng.uniform(4.5, 6.5))
            t = 0.0
            while t <= sw * 2.0:
                p_a = (sx + max(0.0, t - sw), sy + min(sw, t))
                p_b = (sx + min(sw, t), sy + max(0.0, t - sw))
                _wobbly_line(draw, p_a, p_b, rng, color=ink, width=stroke_w, wobble=wobble * 0.7)
                t += step
            _wobbly_polyline(
                draw,
                [(sx, sy), (sx + sw, sy), (sx + sw, sy + sw), (sx, sy + sw), (sx, sy)],
                rng,
                color=ink,
                width=max(1, stroke_w),
                wobble=wobble * 0.6,
            )
        elif style == 1:
            # Cross-hatched filled box
            draw.rectangle([sx, sy, sx + sw, sy + sw], fill=min(120, ink + 25))
            _wobbly_line(draw, (sx, sy), (sx + sw, sy + sw), rng, color=ink, width=stroke_w)
            _wobbly_line(draw, (sx + sw, sy), (sx, sy + sw), rng, color=ink, width=stroke_w)
        else:
            # Solid dark hand-drawn block
            draw.rectangle([sx, sy, sx + sw, sy + sw], fill=ink)
        return

    if cls == SketchClass.START:
        # Letter 'S'
        pts = [
            (sx + sw * 0.82, sy + sw * 0.2),
            (sx + sw * 0.45, sy + sw * 0.05),
            (sx + sw * 0.16, sy + sw * 0.25),
            (sx + sw * 0.35, sy + sw * 0.48),
            (sx + sw * 0.78, sy + sw * 0.58),
            (sx + sw * 0.82, sy + sw * 0.82),
            (sx + sw * 0.45, sy + sw * 0.95),
            (sx + sw * 0.14, sy + sw * 0.78),
        ]
        _wobbly_polyline(draw, pts, rng, color=ink, width=stroke_w, wobble=wobble * 0.7)
        return

    if cls == SketchClass.GOAL:
        if rng.random() < 0.5:
            # Letter 'G'
            pts = [
                (sx + sw * 0.85, sy + sw * 0.24),
                (sx + sw * 0.5, sy + sw * 0.06),
                (sx + sw * 0.15, sy + sw * 0.3),
                (sx + sw * 0.15, sy + sw * 0.74),
                (sx + sw * 0.5, sy + sw * 0.94),
                (sx + sw * 0.85, sy + sw * 0.76),
                (sx + sw * 0.85, sy + sw * 0.52),
                (sx + sw * 0.52, sy + sw * 0.52),
            ]
            _wobbly_polyline(draw, pts, rng, color=ink, width=stroke_w, wobble=wobble * 0.7)
        else:
            # 5-point star
            r_out = sw * 0.52
            r_in = sw * 0.22
            star = []
            for i in range(11):
                ang = -math.pi / 2 + i * math.pi / 5
                rad = r_out if i % 2 == 0 else r_in
                star.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
            _wobbly_polyline(draw, star, rng, color=ink, width=stroke_w, wobble=wobble * 0.5)
        return

    if cls == SketchClass.KEY:
        if rng.random() < 0.6:
            # Key glyph: ring + stem + teeth
            r = sw * 0.22
            draw.ellipse([sx, cy - r, sx + 2 * r, cy + r], outline=ink, width=stroke_w)
            _wobbly_line(
                draw, (sx + 2 * r, cy), (sx + sw, cy), rng, color=ink, width=stroke_w, wobble=0.7
            )
            _wobbly_line(
                draw,
                (sx + sw * 0.76, cy),
                (sx + sw * 0.76, cy + sw * 0.24),
                rng,
                color=ink,
                width=stroke_w,
                wobble=0.5,
            )
            _wobbly_line(
                draw,
                (sx + sw * 0.95, cy),
                (sx + sw * 0.95, cy + sw * 0.20),
                rng,
                color=ink,
                width=stroke_w,
                wobble=0.5,
            )
        else:
            # Letter 'K'
            _wobbly_line(
                draw, (sx + sw * 0.2, sy), (sx + sw * 0.2, sy + sw), rng, color=ink, width=stroke_w
            )
            _wobbly_line(
                draw, (sx + sw * 0.85, sy), (sx + sw * 0.2, cy), rng, color=ink, width=stroke_w
            )
            _wobbly_line(
                draw, (sx + sw * 0.2, cy), (sx + sw * 0.88, sy + sw), rng, color=ink, width=stroke_w
            )
        return

    if cls == SketchClass.DOOR:
        if rng.random() < 0.65:
            # Framed rectangle door + doorknob / bar
            _wobbly_polyline(
                draw,
                [
                    (sx + sw * 0.14, sy),
                    (sx + sw * 0.86, sy),
                    (sx + sw * 0.86, sy + sw),
                    (sx + sw * 0.14, sy + sw),
                    (sx + sw * 0.14, sy),
                ],
                rng,
                color=ink,
                width=stroke_w,
                wobble=wobble * 0.6,
            )
            r = max(2.0, sw * 0.08)
            draw.ellipse([cx + sw * 0.12 - r, cy - r, cx + sw * 0.12 + r, cy + r], fill=ink)
        else:
            # Letter 'D'
            _wobbly_polyline(
                draw,
                [
                    (sx + sw * 0.2, sy),
                    (sx + sw * 0.2, sy + sw),
                    (sx + sw * 0.6, sy + sw * 0.95),
                    (sx + sw * 0.86, cy),
                    (sx + sw * 0.6, sy + sw * 0.05),
                    (sx + sw * 0.2, sy),
                ],
                rng,
                color=ink,
                width=stroke_w,
                wobble=wobble * 0.6,
            )
        return

    if cls == SketchClass.TRAP:
        if rng.random() < 0.65:
            # Spike triangle
            _wobbly_polyline(
                draw,
                [
                    (cx, sy + sw * 0.08),
                    (sx + sw * 0.92, sy + sw * 0.92),
                    (sx + sw * 0.08, sy + sw * 0.92),
                    (cx, sy + sw * 0.08),
                ],
                rng,
                color=ink,
                width=stroke_w,
                wobble=wobble * 0.6,
            )
        else:
            # Letter 'T'
            _wobbly_line(
                draw,
                (sx + sw * 0.1, sy + sw * 0.15),
                (sx + sw * 0.9, sy + sw * 0.15),
                rng,
                color=ink,
                width=stroke_w,
            )
            _wobbly_line(
                draw, (cx, sy + sw * 0.15), (cx, sy + sw * 0.95), rng, color=ink, width=stroke_w
            )
        return

    if cls == SketchClass.HAZARD:
        style = int(rng.integers(0, 3))
        if style == 0:
            # Diamond
            _wobbly_polyline(
                draw,
                [(cx, sy), (sx + sw, cy), (cx, sy + sw), (sx, cy), (cx, sy)],
                rng,
                color=ink,
                width=stroke_w,
                wobble=wobble * 0.6,
            )
            _wobbly_line(
                draw,
                (cx, sy + sw * 0.28),
                (cx, sy + sw * 0.62),
                rng,
                color=ink,
                width=max(1, stroke_w),
            )
            draw.ellipse([cx - 2, sy + sw * 0.72 - 2, cx + 2, sy + sw * 0.72 + 2], fill=ink)
        elif style == 1:
            # Lightning bolt
            _wobbly_polyline(
                draw,
                [
                    (cx + sw * 0.15, sy),
                    (cx - sw * 0.25, cy),
                    (cx + sw * 0.12, cy),
                    (cx - sw * 0.18, sy + sw),
                ],
                rng,
                color=ink,
                width=stroke_w,
                wobble=wobble * 0.5,
            )
        else:
            # Letter 'H'
            _wobbly_line(
                draw,
                (sx + sw * 0.18, sy),
                (sx + sw * 0.18, sy + sw),
                rng,
                color=ink,
                width=stroke_w,
            )
            _wobbly_line(
                draw,
                (sx + sw * 0.82, sy),
                (sx + sw * 0.82, sy + sw),
                rng,
                color=ink,
                width=stroke_w,
            )
            _wobbly_line(
                draw, (sx + sw * 0.18, cy), (sx + sw * 0.82, cy), rng, color=ink, width=stroke_w
            )
        return

    # SketchClass.UNKNOWN — rejection class trained across 5 distinct OOD defect subtypes
    subtype = str(REJECTION_SUBTYPES[int(rng.integers(0, len(REJECTION_SUBTYPES)))])
    _draw_unknown_subtype(
        canvas, subtype, x0, y0, size, rng, ink=ink, stroke_w=stroke_w, wobble=wobble
    )


def _draw_unknown_subtype(
    canvas: Image.Image,
    subtype: str,
    x0: float,
    y0: float,
    size: float,
    rng: np.random.Generator,
    *,
    ink: int,
    stroke_w: int,
    wobble: float,
) -> None:
    draw = ImageDraw.Draw(canvas)
    if subtype == "smudge":
        arr = np.zeros((int(size), int(size)), dtype=np.float32)
        for _ in range(int(rng.integers(3, 7))):
            rr = int(rng.uniform(size * 0.2, size * 0.8))
            cc = int(rng.uniform(size * 0.2, size * 0.8))
            rad = int(rng.uniform(size * 0.12, size * 0.28))
            yy, xx = np.ogrid[: int(size), : int(size)]
            arr[(yy - rr) ** 2 + (xx - cc) ** 2 <= rad**2] = rng.uniform(0.35, 0.8)
        arr = gaussian_filter(arr, sigma=rng.uniform(2.0, 4.0))
        patch = np.asarray(
            canvas.crop((int(x0), int(y0), int(x0 + size), int(y0 + size))), dtype=np.float32
        )
        patch = np.clip(patch * (1.0 - 0.85 * arr), 0.0, 255.0).astype(np.uint8)
        canvas.paste(Image.fromarray(patch), (int(x0), int(y0)))
    elif subtype == "partial_symbol":
        base_cls = int(rng.integers(2, 8))
        _draw_symbol(canvas, base_cls, x0, y0, size, rng, ink=ink, stroke_w=stroke_w, wobble=wobble)
        # Erase 45-70% of the symbol with paper color
        paper = int(rng.uniform(225, 248))
        if rng.random() < 0.5:
            ex = x0 + size * rng.uniform(0.32, 0.55)
            draw.rectangle([ex, y0, x0 + size, y0 + size], fill=paper)
        else:
            ey = y0 + size * rng.uniform(0.32, 0.55)
            draw.rectangle([x0, ey, x0 + size, y0 + size], fill=paper)
    elif subtype == "double_drawn":
        c1 = int(rng.integers(2, 8))
        c2 = int(rng.integers(2, 8))
        while c2 == c1:
            c2 = int(rng.integers(2, 8))
        _draw_symbol(canvas, c1, x0, y0, size, rng, ink=ink, stroke_w=stroke_w, wobble=wobble)
        _draw_symbol(canvas, c2, x0, y0, size, rng, ink=ink, stroke_w=stroke_w, wobble=wobble)
    elif subtype == "out_of_legend":
        # Random unseen strokes resembling letters/digits/zigzags not in legend
        n_strokes = int(rng.integers(2, 5))
        pts = [
            (
                x0 + rng.uniform(0.18, 0.82) * size,
                y0 + rng.uniform(0.18, 0.82) * size,
            )
            for _ in range(n_strokes + 1)
        ]
        _wobbly_polyline(draw, pts, rng, color=ink, width=stroke_w, wobble=wobble)
        if rng.random() < 0.5:
            r = size * rng.uniform(0.12, 0.25)
            cx = x0 + size * rng.uniform(0.35, 0.65)
            cy = y0 + size * rng.uniform(0.35, 0.65)
            draw.arc([cx - r, cy - r, cx + r, cy + r], start=20, end=290, fill=ink, width=stroke_w)
    else:  # heavy_blotch / crossed-out scribble
        for _ in range(int(rng.integers(5, 10))):
            p0 = (x0 + rng.uniform(0.1, 0.9) * size, y0 + rng.uniform(0.1, 0.9) * size)
            p1 = (x0 + rng.uniform(0.1, 0.9) * size, y0 + rng.uniform(0.1, 0.9) * size)
            _wobbly_line(draw, p0, p1, rng, color=ink, width=max(2, stroke_w), wobble=wobble * 1.4)


def _apply_paper_and_lighting(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape

    # Smooth uneven lighting gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy /= max(1, h - 1)
    xx /= max(1, w - 1)
    gx = rng.uniform(-0.22, 0.22)
    gy = rng.uniform(-0.22, 0.22)
    light = 1.0 + gx * (xx - 0.5) + gy * (yy - 0.5)
    # Paper texture (low-freq + fine grain)
    coarse = gaussian_filter(
        rng.normal(0.0, 0.05, (h // 4 + 1, w // 4 + 1)).astype(np.float32), 1.5
    )
    coarse = np.kron(coarse, np.ones((4, 4), dtype=np.float32))[:h, :w]
    grain = rng.normal(0.0, rng.uniform(0.01, 0.035), (h, w)).astype(np.float32)

    out = np.clip(arr * light + coarse + grain, 0.0, 1.0)
    out_img = Image.fromarray((out * 255.0).astype(np.uint8), mode="L")
    if rng.random() < 0.7:
        out_img = out_img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.1))))
    return out_img


def render_sketch_board(
    labels: np.ndarray,
    *,
    cell_px: int = 48,
    rng: np.random.Generator | None = None,
    apply_perspective: bool = True,
    apply_aug: bool = True,
) -> tuple[Image.Image, list[tuple[float, float]]]:
    """Render a full (H, W) SketchClass grid as a synthetic hand-drawn grayscale image.

    Returns (board_image, corners_px) where corners_px are the 4 warped grid corners
    (TL, TR, BR, BL) so callers can test perspective rectification end-to-end.
    """
    gen = rng if rng is not None else np.random.default_rng()
    h, w = labels.shape
    margin = cell_px // 2
    bw, bh = w * cell_px + 2 * margin, h * cell_px + 2 * margin
    paper_val = int(gen.uniform(226, 248)) if apply_aug else 245
    canvas = Image.new("L", (bw, bh), color=paper_val)
    draw = ImageDraw.Draw(canvas)

    grid_ink = int(gen.uniform(50, 120)) if apply_aug else 60
    grid_w = int(gen.integers(1, 3)) if apply_aug else 2
    wobble = float(gen.uniform(0.6, 1.8)) if apply_aug else 0.5

    # Draw wobbly grid lines
    for r in range(h + 1):
        y = margin + r * cell_px
        _wobbly_line(
            draw,
            (margin, y),
            (margin + w * cell_px, y),
            gen,
            color=grid_ink,
            width=grid_w,
            wobble=wobble,
        )
    for c in range(w + 1):
        x = margin + c * cell_px
        _wobbly_line(
            draw,
            (x, margin),
            (x, margin + h * cell_px),
            gen,
            color=grid_ink,
            width=grid_w,
            wobble=wobble,
        )

    # Draw each cell's symbol
    for r in range(h):
        for c in range(w):
            ink = int(gen.uniform(15, 75)) if apply_aug else 25
            sw = int(gen.integers(2, 5)) if apply_aug else 3
            _draw_symbol(
                canvas,
                int(labels[r, c]),
                margin + c * cell_px,
                margin + r * cell_px,
                float(cell_px),
                gen,
                ink=ink,
                stroke_w=sw,
                wobble=wobble,
            )

    if apply_aug:
        # Random stray marks across the page
        for _ in range(int(gen.integers(0, 6))):
            px, py = gen.uniform(0, bw), gen.uniform(0, bh)
            ang = gen.uniform(0, 2 * math.pi)
            ln = gen.uniform(3, 14)
            _wobbly_line(
                draw,
                (px, py),
                (px + ln * math.cos(ang), py + ln * math.sin(ang)),
                gen,
                color=int(gen.uniform(40, 150)),
                width=1,
                wobble=0.5,
                segments=2,
            )
        canvas = _apply_paper_and_lighting(canvas, gen)

    corners = [
        (float(margin), float(margin)),
        (float(margin + w * cell_px), float(margin)),
        (float(margin + w * cell_px), float(margin + h * cell_px)),
        (float(margin), float(margin + h * cell_px)),
    ]

    if apply_perspective and apply_aug:
        jit = cell_px * 0.16
        warped_corners = [
            (cx + float(gen.uniform(-jit, jit)), cy + float(gen.uniform(-jit, jit)))
            for cx, cy in corners
        ]
        # PIL PERSPECTIVE maps destination pixels -> source pixels
        coeffs = find_perspective_coeffs(warped_corners, corners)
        canvas = canvas.transform(
            (bw, bh),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BILINEAR,
            fillcolor=paper_val,
        )
        return canvas, warped_corners

    return canvas, corners


def rectify_and_crop_cells(
    img: Image.Image,
    corners_px: Sequence[tuple[float, float]],
    grid_height: int,
    grid_width: int,
    *,
    cell_px: int = 48,
) -> np.ndarray:
    """Perspective-rectify board image to (H*cell_px, W*cell_px) and return (H*W, 1, C, C)."""
    gray = img.convert("L")
    dst_w, dst_h = grid_width * cell_px, grid_height * cell_px
    dst_corners = [
        (0.0, 0.0),
        (float(dst_w), 0.0),
        (float(dst_w), float(dst_h)),
        (0.0, float(dst_h)),
    ]
    coeffs = find_perspective_coeffs(dst_corners, corners_px)
    rect = gray.transform(
        (dst_w, dst_h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
    )
    arr = np.asarray(rect, dtype=np.float32) / 255.0
    cells = arr.reshape(grid_height, cell_px, grid_width, cell_px).transpose(0, 2, 1, 3)
    cells = cells.reshape(grid_height * grid_width, 1, cell_px, cell_px)
    # Normalize to [-1, 1]
    return (cells - 0.5) / 0.5


def render_single_cell(
    cls: int,
    *,
    cell_px: int = 48,
    rng: np.random.Generator | None = None,
    apply_aug: bool = True,
) -> np.ndarray:
    """Render one augmented (1, cell_px, cell_px) normalized cell crop on the fly."""
    gen = rng if rng is not None else np.random.default_rng()
    paper_val = int(gen.uniform(226, 248)) if apply_aug else 245
    canvas = Image.new("L", (cell_px, cell_px), color=paper_val)
    draw = ImageDraw.Draw(canvas)

    if apply_aug:
        # Slight border grid lines mimicking cropped board edges
        grid_ink = int(gen.uniform(55, 130))
        grid_w = int(gen.integers(1, 3))
        for p0, p1 in [
            ((0, 0), (cell_px - 1, 0)),
            ((0, cell_px - 1), (cell_px - 1, cell_px - 1)),
            ((0, 0), (0, cell_px - 1)),
            ((cell_px - 1, 0), (cell_px - 1, cell_px - 1)),
        ]:
            if gen.random() < 0.9:
                _wobbly_line(
                    draw, p0, p1, gen, color=grid_ink, width=grid_w, wobble=0.9, segments=3
                )

    ink = int(gen.uniform(15, 75)) if apply_aug else 25
    sw = int(gen.integers(2, 5)) if apply_aug else 3
    wobble = float(gen.uniform(0.6, 1.8)) if apply_aug else 0.5
    _draw_symbol(canvas, cls, 0.0, 0.0, float(cell_px), gen, ink=ink, stroke_w=sw, wobble=wobble)
    if apply_aug:
        angle = float(gen.uniform(-10.0, 10.0))
        canvas = canvas.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=paper_val)
        canvas = _apply_paper_and_lighting(canvas, gen)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return ((arr - 0.5) / 0.5)[None, :, :]


def inject_unknown_cells(
    labels: np.ndarray,
    rng: np.random.Generator,
    *,
    prob: float = 0.05,
) -> np.ndarray:
    """Copy label grid and flip a small fraction of non-start/goal cells to UNKNOWN."""
    out = labels.copy()
    h, w = out.shape
    for r in range(h):
        for c in range(w):
            if out[r, c] in (SketchClass.START, SketchClass.GOAL):
                continue
            if rng.random() < prob:
                out[r, c] = SketchClass.UNKNOWN
    return out


class OnTheFlySketchCellDataset(Dataset[tuple[np.ndarray, int]]):
    """Streaming on-the-fly cell dataset drawn from real split maps (zero disk cache).

    When `balanced=True`, draws approximately uniformly across all 9 SketchClasses
    (pulling real layout cells for classes 0..7 and generating rejection subtypes for 8)
    while retaining map-level seed derivation tied strictly to `maps`.
    """

    def __init__(
        self,
        maps: Sequence[MapSpec],
        *,
        samples_per_epoch: int,
        cell_px: int = 48,
        seed: int = 0,
        balanced: bool = True,
        unknown_prob: float = 0.11,
        apply_aug: bool = True,
    ) -> None:
        self.maps = list(maps)
        self.samples_per_epoch = samples_per_epoch
        self.cell_px = cell_px
        self.seed = seed
        self.epoch = 0
        self.balanced = balanced
        self.unknown_prob = unknown_prob
        self.apply_aug = apply_aug
        self.label_grids = [map_spec_to_label_grid(m) for m in self.maps]
        # Track which classes actually appear in this split (guarantees rare classes sampled)
        self.present_classes = sorted({int(c) for lg in self.label_grids for c in np.unique(lg)})

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        rng = np.random.default_rng(self.seed * 1_000_003 + self.epoch * 97_771 + idx)
        if self.balanced:
            if rng.random() < self.unknown_prob:
                cls = int(SketchClass.UNKNOWN)
            else:
                cls = int(self.present_classes[int(rng.integers(0, len(self.present_classes)))])
        else:
            m_idx = int(rng.integers(0, len(self.label_grids)))
            lg = self.label_grids[m_idx]
            r = int(rng.integers(0, lg.shape[0]))
            c = int(rng.integers(0, lg.shape[1]))
            cls = int(SketchClass.UNKNOWN) if rng.random() < self.unknown_prob else int(lg[r, c])
        cell = render_single_cell(cls, cell_px=self.cell_px, rng=rng, apply_aug=self.apply_aug)
        return cell, cls
