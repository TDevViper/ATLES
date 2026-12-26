"""On-the-fly synthetic hand-drawn grid sketch generator with RAM glyph-mask caching.

Constraints enforced:
- Caches ONLY base per-(font, symbol, pen_style) binary/grayscale glyph masks in RAM.
- All stochastic effects (wobble, thickness, rotation, perspective, lighting, paper texture,
  noise, stray marks, wall shading style) are freshly applied every epoch from seeded RNGs.
- Train and val font sets must be strictly disjoint (verified by `GlyphMaskCache`).
- Supports 4 pen styles (pen, pencil, marker, ballpoint), 3 wall-shading styles
  (solid, hatched, scribbled), and moving hazards drawn as 'H' + directional arrow.
- Zero image files are written to disk.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates
from torch.utils.data import Dataset

from atlas.env.types import MapSpec
from atlas.vision.schema import (
    REJECTION_SUBTYPES,
    SketchClass,
    map_spec_to_label_grid,
)

PEN_STYLES: tuple[str, ...] = ("pen", "pencil", "marker", "ballpoint")
WALL_STYLES: tuple[str, ...] = ("solid", "hatched", "scribbled")
HAZARD_DIRS: tuple[str, ...] = ("up", "down", "left", "right")
ARROW_STYLES: tuple[str, ...] = ("straight", "open_v", "filled", "curved", "below")
DEFAULT_FALLBACK_FONT = "BUILTIN_VECTOR"

_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_BILINEAR_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_coord_grids(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = (h, w)
    if key not in _GRID_CACHE:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ly = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
        lx = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
        _GRID_CACHE[key] = (yy, xx, ly, lx)
    return _GRID_CACHE[key]


def _bilinear_weights(in_n: int, out_n: int) -> np.ndarray:
    """Linear-interpolation matrix mapping length in_n -> out_n (align_corners=False)."""
    pos = (np.arange(out_n, dtype=np.float32) + 0.5) * (in_n / out_n) - 0.5
    pos = np.clip(pos, 0.0, in_n - 1.0)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, in_n - 1)
    frac = (pos - lo).astype(np.float32)
    mat = np.zeros((out_n, in_n), dtype=np.float32)
    idx = np.arange(out_n)
    mat[idx, lo] += 1.0 - frac
    mat[idx, hi] += frac
    return mat


def _bilinear_upsample(coarse: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = coarse.shape
    key = (in_h, in_w, out_h, out_w)
    if key not in _BILINEAR_CACHE:
        _BILINEAR_CACHE[key] = (_bilinear_weights(in_h, out_h), _bilinear_weights(in_w, out_w))
    wy, wx = _BILINEAR_CACHE[key]
    return wy @ coarse @ wx.T


def _dilate_cross_1(b: np.ndarray) -> np.ndarray:
    p = np.pad(b, 1, mode="constant", constant_values=False)
    return p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def _erode_cross_1(b: np.ndarray) -> np.ndarray:
    p = np.pad(b, 1, mode="constant", constant_values=True)
    return p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]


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


def _pen_params(pen_style: str) -> tuple[int, float, float]:
    """Return (base_stroke_w, base_ink_opacity, grain_sigma) for a pen style."""
    if pen_style == "marker":
        return (4, 0.96, 0.02)
    if pen_style == "pencil":
        return (2, 0.62, 0.14)
    if pen_style == "ballpoint":
        return (1, 0.80, 0.06)
    return (2, 0.90, 0.04)  # "pen"


def _draw_arrow_on_mask(
    draw: ImageDraw.ImageDraw,
    direction: str,
    cx: float,
    cy: float,
    span: float,
    width: int,
    *,
    arrow_style: str = "straight",
) -> None:
    """Draw a directional arrow in 1 of 5 styles (straight/open_v/filled/curved/below)."""
    ux, uy = {"up": (0.0, -1.0), "down": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}[
        direction
    ]
    px, py = -uy, ux  # perpendicular unit vector
    half = span * 0.45
    p0 = (cx - ux * half, cy - uy * half)
    p1 = (cx + ux * half, cy + uy * half)
    hw = span * 0.30
    hl = span * 0.34
    h1 = (p1[0] - ux * hl + px * hw, p1[1] - uy * hl + py * hw)
    h2 = (p1[0] - ux * hl - px * hw, p1[1] - uy * hl - py * hw)

    if arrow_style == "curved":
        # Gently arched hand-drawn shaft with open arrowhead
        mid = (cx + px * span * 0.16, cy + py * span * 0.16)
        q1 = (0.5 * (p0[0] + mid[0]) + px * span * 0.06, 0.5 * (p0[1] + mid[1]) + py * span * 0.06)
        q2 = (0.5 * (mid[0] + p1[0]) + px * span * 0.06, 0.5 * (mid[1] + p1[1]) + py * span * 0.06)
        draw.line([p0, q1, mid, q2, p1], fill=255, width=width)
        draw.line([p1, h1], fill=255, width=width)
        draw.line([p1, h2], fill=255, width=width)
    elif arrow_style == "filled":
        base_end = (p1[0] - ux * hl * 0.85, p1[1] - uy * hl * 0.85)
        draw.line([p0, base_end], fill=255, width=max(1, width))
        draw.polygon([p1, h1, h2], fill=255)
    elif arrow_style == "open_v":
        # Slightly wider/shorter sketchy V-head with slight asymmetry
        h1_a = (p1[0] - ux * hl * 1.1 + px * hw * 1.15, p1[1] - uy * hl * 1.1 + py * hw * 1.15)
        h2_a = (p1[0] - ux * hl * 0.9 - px * hw * 0.95, p1[1] - uy * hl * 0.9 - py * hw * 0.95)
        draw.line([p0, p1], fill=255, width=max(1, width))
        draw.line([h1_a, p1, h2_a], fill=255, width=max(1, width))
    else:
        # "straight" and "below"
        draw.line([p0, p1], fill=255, width=max(1, width))
        draw.line([p1, h1], fill=255, width=max(1, width))
        draw.line([p1, h2], fill=255, width=max(1, width))


def _render_base_font_char_mask(
    char: str,
    font_path: str,
    cell_px: int,
    pen_style: str,
    *,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    font_scale: float = 0.66,
) -> np.ndarray:
    """Rasterize one clean glyph mask in [0, 1] (no stochastic augmentation)."""
    stroke_w, _, _ = _pen_params(pen_style)
    canvas = Image.new("L", (cell_px, cell_px), color=0)
    draw = ImageDraw.Draw(canvas)
    if font_path != DEFAULT_FALLBACK_FONT and Path(font_path).exists():
        font_sz = max(12, int(round(cell_px * font_scale)))
        font = ImageFont.truetype(font_path, font_sz)
        bbox = draw.textbbox((0, 0), char, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (cell_px - tw) * 0.5 - bbox[0] + shift_x * cell_px
        ty = (cell_px - th) * 0.5 - bbox[1] + shift_y * cell_px
        sw = max(0, stroke_w - 2) if pen_style == "marker" else 0
        draw.text((tx, ty), char, fill=255, font=font, stroke_width=sw)
    else:
        # Clean vector fallback when running locally without Colab Linux fonts
        pad = cell_px * 0.22
        x0, y0 = pad + shift_x * cell_px, pad + shift_y * cell_px
        sw_box = cell_px - 2 * pad
        cx, cy = x0 + sw_box * 0.5, y0 + sw_box * 0.5
        if char == "S":
            pts = [
                (x0 + sw_box * 0.85, y0 + sw_box * 0.18),
                (x0 + sw_box * 0.45, y0 + sw_box * 0.05),
                (x0 + sw_box * 0.15, y0 + sw_box * 0.28),
                (x0 + sw_box * 0.50, cy),
                (x0 + sw_box * 0.85, y0 + sw_box * 0.72),
                (x0 + sw_box * 0.48, y0 + sw_box * 0.95),
                (x0 + sw_box * 0.12, y0 + sw_box * 0.80),
            ]
            draw.line(pts, fill=255, width=stroke_w)
        elif char == "G":
            pts = [
                (x0 + sw_box * 0.85, y0 + sw_box * 0.22),
                (x0 + sw_box * 0.45, y0 + sw_box * 0.06),
                (x0 + sw_box * 0.14, y0 + sw_box * 0.30),
                (x0 + sw_box * 0.14, y0 + sw_box * 0.74),
                (x0 + sw_box * 0.50, y0 + sw_box * 0.94),
                (x0 + sw_box * 0.86, y0 + sw_box * 0.74),
                (x0 + sw_box * 0.86, cy),
                (x0 + sw_box * 0.52, cy),
            ]
            draw.line(pts, fill=255, width=stroke_w)
        elif char == "K":
            draw.line([(x0 + 3, y0), (x0 + 3, y0 + sw_box)], fill=255, width=stroke_w)
            draw.line([(x0 + sw_box - 2, y0), (x0 + 3, cy)], fill=255, width=stroke_w)
            draw.line([(x0 + 3, cy), (x0 + sw_box, y0 + sw_box)], fill=255, width=stroke_w)
        elif char == "D":
            pts = [
                (x0 + 3, y0),
                (x0 + 3, y0 + sw_box),
                (x0 + sw_box * 0.6, y0 + sw_box * 0.95),
                (x0 + sw_box * 0.9, cy),
                (x0 + sw_box * 0.6, y0 + sw_box * 0.05),
                (x0 + 3, y0),
            ]
            draw.line(pts, fill=255, width=stroke_w)
        elif char == "T":
            draw.line([(x0, y0 + 3), (x0 + sw_box, y0 + 3)], fill=255, width=stroke_w)
            draw.line([(cx, y0 + 3), (cx, y0 + sw_box)], fill=255, width=stroke_w)
        elif char == "H":
            draw.line([(x0 + 2, y0), (x0 + 2, y0 + sw_box)], fill=255, width=stroke_w)
            draw.line(
                [(x0 + sw_box - 2, y0), (x0 + sw_box - 2, y0 + sw_box)], fill=255, width=stroke_w
            )
            draw.line([(x0 + 2, cy), (x0 + sw_box - 2, cy)], fill=255, width=stroke_w)
    return np.asarray(canvas, dtype=np.float32) / 255.0


def _render_base_symbol_mask(
    symbol_key: str,
    font_path: str,
    cell_px: int,
    pen_style: str,
) -> np.ndarray:
    """Render deterministic base mask (0..1 float32) for a (font, symbol, pen_style) key."""
    stroke_w, _, _ = _pen_params(pen_style)
    if symbol_key == "empty":
        return np.zeros((cell_px, cell_px), dtype=np.float32)
    if symbol_key.startswith("char_"):
        return _render_base_font_char_mask(symbol_key[5:], font_path, cell_px, pen_style)
    if symbol_key.startswith("hazard_"):
        parts = symbol_key.split("_", 2)
        direction = parts[1]
        arrow_style = parts[2] if len(parts) > 2 else "straight"
        arrow_img = Image.new("L", (cell_px, cell_px), color=0)
        draw = ImageDraw.Draw(arrow_img)
        if arrow_style == "below":
            h_mask = _render_base_font_char_mask(
                "H", font_path, cell_px, pen_style, shift_x=0.0, shift_y=-0.16, font_scale=0.46
            )
            _draw_arrow_on_mask(
                draw,
                direction,
                cx=cell_px * 0.50,
                cy=cell_px * 0.74,
                span=cell_px * 0.42,
                width=max(1, stroke_w),
                arrow_style="below",
            )
        else:
            h_mask = _render_base_font_char_mask(
                "H", font_path, cell_px, pen_style, shift_x=-0.16, font_scale=0.52
            )
            _draw_arrow_on_mask(
                draw,
                direction,
                cx=cell_px * 0.72,
                cy=cell_px * 0.50,
                span=cell_px * 0.44,
                width=max(1, stroke_w),
                arrow_style=arrow_style,
            )
        a_mask = np.asarray(arrow_img, dtype=np.float32) / 255.0
        return np.maximum(h_mask, a_mask)

    canvas = Image.new("L", (cell_px, cell_px), color=0)
    draw = ImageDraw.Draw(canvas)
    pad = cell_px * 0.18
    sw = cell_px - 2 * pad
    cx, cy = cell_px * 0.5, cell_px * 0.5
    if symbol_key == "goal_star":
        r_out, r_in = sw * 0.52, sw * 0.22
        pts = [
            (
                cx + (r_out if i % 2 == 0 else r_in) * math.cos(-math.pi / 2 + i * math.pi / 5),
                cy + (r_out if i % 2 == 0 else r_in) * math.sin(-math.pi / 2 + i * math.pi / 5),
            )
            for i in range(11)
        ]
        draw.line(pts, fill=255, width=stroke_w)
    elif symbol_key == "key_icon":
        r = sw * 0.22
        draw.ellipse([pad, cy - r, pad + 2 * r, cy + r], outline=255, width=stroke_w)
        draw.line([(pad + 2 * r, cy), (pad + sw, cy)], fill=255, width=stroke_w)
        draw.line(
            [(pad + sw * 0.76, cy), (pad + sw * 0.76, cy + sw * 0.24)], fill=255, width=stroke_w
        )
        draw.line(
            [(pad + sw * 0.96, cy), (pad + sw * 0.96, cy + sw * 0.20)], fill=255, width=stroke_w
        )
    elif symbol_key == "door_icon":
        draw.rectangle(
            [pad + sw * 0.14, pad, pad + sw * 0.86, pad + sw], outline=255, width=stroke_w
        )
        r = max(2.0, sw * 0.08)
        draw.ellipse([cx + sw * 0.12 - r, cy - r, cx + sw * 0.12 + r, cy + r], fill=255)
    elif symbol_key == "trap_icon":
        draw.line(
            [
                (cx, pad + sw * 0.08),
                (pad + sw * 0.92, pad + sw * 0.92),
                (pad + sw * 0.08, pad + sw * 0.92),
                (cx, pad + sw * 0.08),
            ],
            fill=255,
            width=stroke_w,
        )
    elif symbol_key == "wall_solid":
        draw.rectangle([pad * 0.5, pad * 0.5, cell_px - pad * 0.5, cell_px - pad * 0.5], fill=255)
    elif symbol_key == "wall_hatched":
        p0, p1 = pad * 0.5, cell_px - pad * 0.5
        step = max(5.0, (p1 - p0) / 5.5)
        t = 0.0
        span = p1 - p0
        while t <= span * 2.0:
            draw.line(
                [
                    (p0 + max(0.0, t - span), p0 + min(span, t)),
                    (p0 + min(span, t), p0 + max(0.0, t - span)),
                ],
                fill=255,
                width=max(1, stroke_w),
            )
            t += step
        draw.rectangle([p0, p0, p1, p1], outline=255, width=max(1, stroke_w))
    elif symbol_key == "wall_scribbled":
        p0, p1 = pad * 0.55, cell_px - pad * 0.55
        rows = np.linspace(p0, p1, 7)
        pts = [(p0 if i % 2 == 0 else p1, float(y)) for i, y in enumerate(rows)]
        draw.line(pts, fill=255, width=max(2, stroke_w))
        draw.line([(p0, p0), (p1, p1)], fill=255, width=max(1, stroke_w))
        draw.line([(p1, p0), (p0, p1)], fill=255, width=max(1, stroke_w))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def _symbol_keys_for_class(cls: int, *, hazard_dir: str | None = None) -> tuple[str, ...]:
    if cls == SketchClass.EMPTY:
        return ("empty",)
    if cls == SketchClass.WALL:
        return tuple(f"wall_{w}" for w in WALL_STYLES)
    if cls == SketchClass.START:
        return ("char_S",)
    if cls == SketchClass.GOAL:
        return ("char_G", "goal_star")
    if cls == SketchClass.KEY:
        return ("char_K", "key_icon")
    if cls == SketchClass.DOOR:
        return ("char_D", "door_icon")
    if cls == SketchClass.TRAP:
        return ("char_T", "trap_icon")
    if cls == SketchClass.HAZARD:
        if hazard_dir in HAZARD_DIRS:
            return tuple(f"hazard_{hazard_dir}_{st}" for st in ARROW_STYLES)
        return tuple(f"hazard_{d}_{st}" for d in HAZARD_DIRS for st in ARROW_STYLES)
    return ()


class GlyphMaskCache:
    """In-RAM cache strictly storing base (font, symbol, pen_style) masks.

    Enforces train_fonts and val_fonts are completely disjoint sets.
    """

    def __init__(
        self,
        train_fonts: Sequence[str],
        val_fonts: Sequence[str],
        *,
        cell_px: int = 48,
        enabled: bool = True,
    ) -> None:
        t_set = set(train_fonts)
        v_set = set(val_fonts)
        if t_set & v_set:
            raise ValueError(
                f"Train and val fonts must be disjoint! Overlap: {sorted(t_set & v_set)}"
            )
        self.train_fonts = tuple(train_fonts)
        self.val_fonts = tuple(val_fonts)
        self.cell_px = cell_px
        self.enabled = enabled
        self._cache: dict[tuple[str, str, str], np.ndarray] = {}
        self.split_access: dict[str, set[str]] = {"train": set(), "val": set()}

    def get(self, font_path: str, symbol_key: str, pen_style: str, *, split: str) -> np.ndarray:
        if split == "train" and font_path not in self.train_fonts:
            raise ValueError(f"Font {font_path} not authorized for train split!")
        if split == "val" and font_path not in self.val_fonts:
            raise ValueError(f"Font {font_path} not authorized for val split!")
        self.split_access[split].add(font_path)
        key = (font_path, symbol_key, pen_style)
        if self.enabled and key in self._cache:
            return self._cache[key]
        mask = _render_base_symbol_mask(symbol_key, font_path, self.cell_px, pen_style)
        if self.enabled:
            self._cache[key] = mask
        return mask

    def size_bytes(self) -> int:
        return sum(arr.nbytes for arr in self._cache.values())


def _apply_fresh_wobble_and_thickness(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply fresh elastic wobble and morphological thickness jitter per sample."""
    h, w = mask.shape
    if mask.max() < 1e-4:
        return mask
    # Thickness jitter (erode or dilate randomly, 4-connected cross)
    th_choice = int(rng.integers(0, 4))
    if th_choice == 1:
        mask = _dilate_cross_1(mask > 0.35).astype(np.float32) * mask.max()
    elif th_choice == 2:
        er = _erode_cross_1(mask > 0.35)
        if er.any():
            mask = er.astype(np.float32) * mask.max()

    # Fast smooth elastic wobble: sample coarse (6, 6) displacement & upsample bilinearly
    amp = float(rng.uniform(0.6, 2.0))
    ch, cw = max(3, h // 8), max(3, w // 8)
    dx_c = rng.normal(0.0, amp, (ch, cw)).astype(np.float32)
    dy_c = rng.normal(0.0, amp, (ch, cw)).astype(np.float32)
    dx = _bilinear_upsample(dx_c, h, w)
    dy = _bilinear_upsample(dy_c, h, w)
    yy, xx, _, _ = _get_coord_grids(h, w)
    warped = map_coordinates(mask, [yy + dy, xx + dx], order=1, mode="constant", cval=0.0)
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


def _draw_unknown_mask(
    cell_px: int,
    rng: np.random.Generator,
    font_path: str,
    pen_style: str,
    cache: GlyphMaskCache | None,
    split: str,
    *,
    exclude_subtype: str | None = None,
    only_subtype: str | None = None,
) -> np.ndarray:
    if only_subtype is not None:
        subtype = only_subtype
    else:
        pool = [s for s in REJECTION_SUBTYPES if s != exclude_subtype]
        subtype = str(pool[int(rng.integers(0, len(pool)))])

    if subtype == "smudge":
        arr = np.zeros((cell_px, cell_px), dtype=np.float32)
        yy, xx = np.ogrid[:cell_px, :cell_px]
        for _ in range(int(rng.integers(3, 7))):
            rr = int(rng.uniform(cell_px * 0.2, cell_px * 0.8))
            cc = int(rng.uniform(cell_px * 0.2, cell_px * 0.8))
            rad = int(rng.uniform(cell_px * 0.12, cell_px * 0.28))
            arr[(yy - rr) ** 2 + (xx - cc) ** 2 <= rad**2] = float(rng.uniform(0.45, 0.9))
        return np.clip(gaussian_filter(arr, sigma=float(rng.uniform(2.0, 4.0))), 0.0, 1.0)

    if subtype == "partial_symbol":
        base_cls = int(rng.integers(2, 8))
        keys = _symbol_keys_for_class(base_cls)
        skey = keys[int(rng.integers(0, len(keys)))]
        m = (
            cache.get(font_path, skey, pen_style, split=split).copy()
            if cache is not None
            else _render_base_symbol_mask(skey, font_path, cell_px, pen_style)
        )
        m = _apply_fresh_wobble_and_thickness(m, rng)
        cut = int(cell_px * rng.uniform(0.32, 0.56))
        if rng.random() < 0.5:
            m[:, cut:] = 0.0
        else:
            m[cut:, :] = 0.0
        return m

    if subtype == "double_drawn":
        c1 = int(rng.integers(2, 8))
        c2 = int(rng.integers(2, 8))
        while c2 == c1:
            c2 = int(rng.integers(2, 8))
        k1 = _symbol_keys_for_class(c1)[0]
        k2 = _symbol_keys_for_class(c2)[0]
        m1 = (
            cache.get(font_path, k1, pen_style, split=split)
            if cache is not None
            else _render_base_symbol_mask(k1, font_path, cell_px, pen_style)
        )
        m2 = (
            cache.get(font_path, k2, pen_style, split=split)
            if cache is not None
            else _render_base_symbol_mask(k2, font_path, cell_px, pen_style)
        )
        return np.maximum(
            _apply_fresh_wobble_and_thickness(m1, rng),
            _apply_fresh_wobble_and_thickness(m2, rng),
        )

    if subtype == "out_of_legend":
        ch = str(
            ["A", "B", "C", "E", "F", "L", "M", "P", "Q", "W", "Z", "?", "3", "7"][
                int(rng.integers(0, 14))
            ]
        )
        img = Image.new("L", (cell_px, cell_px), color=0)
        draw = ImageDraw.Draw(img)
        if font_path != DEFAULT_FALLBACK_FONT and Path(font_path).exists():
            font = ImageFont.truetype(font_path, max(12, int(round(cell_px * 0.64))))
            bbox = draw.textbbox((0, 0), ch, font=font)
            tx = (cell_px - (bbox[2] - bbox[0])) * 0.5 - bbox[0]
            ty = (cell_px - (bbox[3] - bbox[1])) * 0.5 - bbox[1]
            draw.text((tx, ty), ch, fill=255, font=font)
        else:
            pts = [
                (rng.uniform(0.18, 0.82) * cell_px, rng.uniform(0.18, 0.82) * cell_px)
                for _ in range(4)
            ]
            draw.line(pts, fill=255, width=max(2, _pen_params(pen_style)[0]))
        return np.asarray(img, dtype=np.float32) / 255.0

    # heavy_blotch
    img = Image.new("L", (cell_px, cell_px), color=0)
    draw = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(6, 11))):
        p0 = (rng.uniform(0.08, 0.92) * cell_px, rng.uniform(0.08, 0.92) * cell_px)
        p1 = (rng.uniform(0.08, 0.92) * cell_px, rng.uniform(0.08, 0.92) * cell_px)
        draw.line([p0, p1], fill=255, width=max(2, _pen_params(pen_style)[0]))
    return np.asarray(img, dtype=np.float32) / 255.0


def _apply_crop_jitter(arr: np.ndarray, rng: np.random.Generator, paper: float) -> np.ndarray:
    """Shift up to +/-3 px and scale 0.95-1.05 around cell center to mimic crop misalignment."""
    h, w = arr.shape
    cx, cy = w * 0.5, h * 0.5
    scale = float(rng.uniform(0.95, 1.05))
    tx = float(rng.uniform(-3.0, 3.0))
    ty = float(rng.uniform(-3.0, 3.0))
    inv_s = 1.0 / scale
    coeffs = (inv_s, 0.0, cx - cx * inv_s - tx, 0.0, inv_s, cy - cy * inv_s - ty)
    im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    im = im.transform(
        (w, h),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=int(np.clip(paper, 0.7, 1.0) * 255),
    )
    return np.asarray(im, dtype=np.float32) / 255.0


def _compose_cell_image(
    ink_mask: np.ndarray,
    pen_style: str,
    rng: np.random.Generator,
    *,
    apply_aug: bool = True,
    add_border: bool = True,
    rotation_deg: float = 10.0,
    crop_jitter: bool = False,
    stray_mark_aug: bool = False,
) -> np.ndarray:
    """Apply fresh pen grain, border, stray marks, rotation, lighting, texture, blur, noise."""
    h, w = ink_mask.shape
    _, base_opacity, pen_grain = _pen_params(pen_style)
    paper = float(rng.uniform(0.86, 0.98)) if apply_aug else 0.96

    arr = np.full((h, w), paper, dtype=np.float32)

    if ink_mask.max() > 1e-4:
        opacity = float(np.clip(base_opacity * rng.uniform(0.8, 1.15), 0.35, 1.0))
        if apply_aug and pen_grain > 0.0:
            tex = np.clip(1.0 + rng.normal(0.0, pen_grain, (h, w)).astype(np.float32), 0.4, 1.2)
        else:
            tex = 1.0
        ink_strength = np.clip(ink_mask * opacity * tex, 0.0, 1.0)
        arr = arr * (1.0 - ink_strength) + (0.04 * ink_strength)

    if apply_aug and rng.random() < 0.3:
        # Stray mark / dust fleck
        rr = int(rng.integers(2, h - 2))
        cc = int(rng.integers(2, w - 2))
        arr[rr - 1 : rr + 1, cc - 1 : cc + 1] *= float(rng.uniform(0.3, 0.7))

    if apply_aug:
        angle = float(rng.uniform(-rotation_deg, rotation_deg))
        im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
        im = im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=int(paper * 255))
        if rng.random() < 0.65:
            im = im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.25, 0.95))))
        arr = np.asarray(im, dtype=np.float32) / 255.0

        # Fresh uneven lighting gradient + paper texture + pixel noise
        _, _, yy, xx = _get_coord_grids(h, w)
        light = 1.0 + float(rng.uniform(-0.22, 0.22)) * xx + float(rng.uniform(-0.22, 0.22)) * yy
        coarse_raw = rng.normal(0.0, 0.035, (max(2, h // 8), max(2, w // 8))).astype(np.float32)
        coarse = _bilinear_upsample(coarse_raw, h, w)
        noise = rng.normal(0.0, float(rng.uniform(0.008, 0.03)), (h, w)).astype(np.float32)
        arr = np.clip(arr * light + coarse + noise, 0.0, 1.0)

        # Draw cell grid borders AFTER rotation independently per side (0-2 px) so CNN
        # handles asymmetric grid-line crops and imperfect real-photo rectification.
        if add_border:
            base_gc = float(rng.uniform(0.22, 0.55))
            g_top = int(rng.choice([0, 1, 1, 2]))
            g_bot = int(rng.choice([0, 1, 1, 2]))
            g_left = int(rng.choice([0, 1, 1, 2]))
            g_right = int(rng.choice([0, 1, 1, 2]))
            if g_top > 0:
                arr[:g_top, :] = float(np.clip(base_gc + rng.uniform(-0.06, 0.06), 0.12, 0.70))
            if g_bot > 0:
                arr[-g_bot:, :] = float(np.clip(base_gc + rng.uniform(-0.06, 0.06), 0.12, 0.70))
            if g_left > 0:
                arr[:, :g_left] = float(np.clip(base_gc + rng.uniform(-0.06, 0.06), 0.12, 0.70))
            if g_right > 0:
                arr[:, -g_right:] = float(np.clip(base_gc + rng.uniform(-0.06, 0.06), 0.12, 0.70))

        if crop_jitter:
            arr = _apply_crop_jitter(arr, rng, paper)

        if stray_mark_aug:
            # Uniform levels 0..2 stray line marks matching the stress-test distribution.
            # Ground-truth label remains the cell's original underlying class (NOT unknown).
            n_marks = int(rng.integers(0, 3))
            if n_marks > 0:
                im_sm = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
                draw_sm = ImageDraw.Draw(im_sm)
                for _ in range(n_marks):
                    p0 = (float(rng.uniform(2, w - 2)), float(rng.uniform(2, h - 2)))
                    p1 = (
                        p0[0] + float(rng.uniform(-12, 12)),
                        p0[1] + float(rng.uniform(-12, 12)),
                    )
                    draw_sm.line(
                        [p0, p1],
                        fill=int(rng.uniform(10, 70)),
                        width=int(rng.integers(1, 3)),
                    )
                arr = np.asarray(im_sm, dtype=np.float32) / 255.0

    return ((arr - 0.5) / 0.5)[None, :, :].astype(np.float32)


def render_single_cell(
    cls: int,
    *,
    cell_px: int = 48,
    rng: np.random.Generator | None = None,
    apply_aug: bool = True,
    add_border: bool = True,
    crop_jitter: bool = False,
    stray_mark_aug: bool = False,
    font_path: str = DEFAULT_FALLBACK_FONT,
    pen_style: str | None = None,
    hazard_dir: str | None = None,
    cache: GlyphMaskCache | None = None,
    split: str = "train",
    exclude_subtype: str | None = None,
    only_subtype: str | None = None,
) -> np.ndarray:
    """Render one normalized (1, cell_px, cell_px) cell using fresh stochastic augmentations."""
    gen = rng if rng is not None else np.random.default_rng()
    pen = pen_style or str(PEN_STYLES[int(gen.integers(0, len(PEN_STYLES)))])

    if cls == SketchClass.UNKNOWN:
        mask = _draw_unknown_mask(
            cell_px,
            gen,
            font_path,
            pen,
            cache,
            split,
            exclude_subtype=exclude_subtype,
            only_subtype=only_subtype,
        )
    else:
        keys = _symbol_keys_for_class(cls, hazard_dir=hazard_dir)
        skey = keys[int(gen.integers(0, len(keys)))]
        base = (
            cache.get(font_path, skey, pen, split=split)
            if cache is not None
            else _render_base_symbol_mask(skey, font_path, cell_px, pen)
        )
        mask = _apply_fresh_wobble_and_thickness(base, gen) if apply_aug else base
    return _compose_cell_image(
        mask,
        pen,
        gen,
        apply_aug=apply_aug,
        add_border=add_border,
        crop_jitter=crop_jitter,
        stray_mark_aug=stray_mark_aug,
    )


def render_sketch_board(
    labels: np.ndarray,
    *,
    cell_px: int = 48,
    rng: np.random.Generator | None = None,
    apply_perspective: bool = True,
    apply_aug: bool = True,
    fonts: Sequence[str] = (DEFAULT_FALLBACK_FONT,),
    cache: GlyphMaskCache | None = None,
    split: str = "val",
    hazard_dirs: dict[tuple[int, int], str] | None = None,
    only_unknown_subtype: str | None = None,
    unknown_subtype_grid: np.ndarray | None = None,
) -> tuple[Image.Image, list[tuple[float, float]]]:
    """Render a full (H, W) SketchClass grid as a grayscale board image with perspective."""
    gen = rng if rng is not None else np.random.default_rng()
    h, w = labels.shape
    margin = cell_px // 2
    bw, bh = w * cell_px + 2 * margin, h * cell_px + 2 * margin
    paper_val = int(gen.uniform(222, 248)) if apply_aug else 245
    canvas = np.full((bh, bw), float(paper_val) / 255.0, dtype=np.float32)

    pen = str(PEN_STYLES[int(gen.integers(0, len(PEN_STYLES)))])
    font = str(fonts[int(gen.integers(0, len(fonts)))])

    for r in range(h):
        for c in range(w):
            cls = int(labels[r, c])
            hdir = hazard_dirs.get((r, c)) if hazard_dirs else None
            sub_override = None
            if cls == SketchClass.UNKNOWN:
                if unknown_subtype_grid is not None and int(unknown_subtype_grid[r, c]) >= 0:
                    sub_override = REJECTION_SUBTYPES[int(unknown_subtype_grid[r, c])]
                else:
                    sub_override = only_unknown_subtype
            cell_norm = render_single_cell(
                cls,
                cell_px=cell_px,
                rng=gen,
                apply_aug=apply_aug,
                add_border=False,
                crop_jitter=False,
                font_path=font,
                pen_style=pen,
                hazard_dir=hdir,
                cache=cache,
                split=split,
                only_subtype=sub_override,
            )
            patch = np.clip(cell_norm[0] * 0.5 + 0.5, 0.0, 1.0)
            y0, x0 = margin + r * cell_px, margin + c * cell_px
            canvas[y0 : y0 + cell_px, x0 : x0 + cell_px] = patch

    # Draw centered grid lines directly into canvas so width=2 splits 1 px per adjacent cell
    grid_ink = (float(gen.uniform(55, 115)) if apply_aug else 60.0) / 255.0
    grid_w = int(gen.integers(1, 3)) if apply_aug else 2
    x_start, x_end = margin, margin + w * cell_px
    y_start, y_end = margin, margin + h * cell_px
    for r in range(h + 1):
        y = margin + r * cell_px
        y0 = max(0, y - (grid_w // 2))
        y1 = min(bh, y0 + grid_w)
        canvas[y0:y1, x_start : min(bw, x_end + 1)] = grid_ink
    for c in range(w + 1):
        x = margin + c * cell_px
        x0 = max(0, x - (grid_w // 2))
        x1 = min(bw, x0 + grid_w)
        canvas[y_start : min(bh, y_end + 1), x0:x1] = grid_ink
    img = Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")

    corners = [
        (float(margin), float(margin)),
        (float(margin + w * cell_px), float(margin)),
        (float(margin + w * cell_px), float(margin + h * cell_px)),
        (float(margin), float(margin + h * cell_px)),
    ]
    if apply_perspective and apply_aug:
        jit = cell_px * 0.14
        warped = [
            (cx + float(gen.uniform(-jit, jit)), cy + float(gen.uniform(-jit, jit)))
            for cx, cy in corners
        ]
        coeffs = find_perspective_coeffs(warped, corners)
        img = img.transform(
            (bw, bh),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BILINEAR,
            fillcolor=paper_val,
        )
        return img, warped
    return img, corners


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
    return (cells - 0.5) / 0.5


def apply_stress_degradation(
    cells: np.ndarray,
    kind: str,
    level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply controlled stress degradation to normalized (N, 1, H, W) cell crops."""
    out = np.empty_like(cells, dtype=np.float32)
    for i in range(len(cells)):
        arr = np.clip(cells[i, 0] * 0.5 + 0.5, 0.0, 1.0)
        h, w = arr.shape
        if kind == "blur":
            arr = gaussian_filter(arr, sigma=float(level))
        elif kind == "rotation":
            ang = float(rng.choice([-1.0, 1.0]) * level)
            im = Image.fromarray((arr * 255.0).astype(np.uint8), mode="L")
            im = im.rotate(
                ang, resample=Image.Resampling.BILINEAR, fillcolor=int(np.median(arr) * 255)
            )
            arr = np.asarray(im, dtype=np.float32) / 255.0
        elif kind == "lighting_gradient":
            xx = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
            yy = np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None]
            grad = 1.0 + float(level) * (xx * float(rng.choice([-1, 1])) + yy * 0.5)
            arr = np.clip(arr * grad, 0.0, 1.0)
        elif kind == "contrast_drop":
            mean_v = float(arr.mean())
            arr = np.clip((arr - mean_v) * float(level) + mean_v, 0.0, 1.0)
        elif kind == "stray_marks":
            im = Image.fromarray((arr * 255.0).astype(np.uint8), mode="L")
            draw = ImageDraw.Draw(im)
            for _ in range(int(level)):
                p0 = (rng.uniform(2, w - 2), rng.uniform(2, h - 2))
                p1 = (p0[0] + rng.uniform(-12, 12), p0[1] + rng.uniform(-12, 12))
                draw.line([p0, p1], fill=int(rng.uniform(10, 70)), width=int(rng.integers(1, 3)))
            arr = np.asarray(im, dtype=np.float32) / 255.0
        elif kind == "stray_marks_ood":
            # OOD stray-mark generator NOT used in training:
            # - Curved multi-segment scribbles / arcs spanning 14-26 px (vs straight +/-12 px)
            # - Thicker feathered mid-gray charcoal/highlighter strokes (width 2-4, blur 0.6)
            # - Higher density: level L curved strokes + 3*L scattered pencil speckles
            n_strokes = int(level)
            stroke_layer = Image.new("L", (w, h), color=0)
            draw = ImageDraw.Draw(stroke_layer)
            for _ in range(n_strokes):
                x0 = float(rng.uniform(4, w - 4))
                y0 = float(rng.uniform(4, h - 4))
                base_ang = float(rng.uniform(0.0, 2.0 * math.pi))
                n_seg = int(rng.integers(4, 7))
                pts = [(x0, y0)]
                cx_p, cy_p = x0, y0
                step_len = float(rng.uniform(3.5, 6.0))
                turn = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.95))
                ang = base_ang
                for _s in range(n_seg):
                    ang += turn + float(rng.uniform(-0.25, 0.25))
                    cx_p = float(np.clip(cx_p + step_len * math.cos(ang), 1.0, w - 2.0))
                    cy_p = float(np.clip(cy_p + step_len * math.sin(ang), 1.0, h - 2.0))
                    pts.append((cx_p, cy_p))
                alpha_val = int(rng.uniform(110, 200))
                draw.line(pts, fill=alpha_val, width=int(rng.integers(2, 5)), joint="curve")
            for _ in range(n_strokes * 3):
                sx = int(rng.integers(2, w - 3))
                sy = int(rng.integers(2, h - 3))
                rad = int(rng.choice([0, 1]))
                draw.ellipse(
                    [sx - rad, sy - rad, sx + rad, sy + rad],
                    fill=int(rng.uniform(90, 175)),
                )
            mask = gaussian_filter(np.asarray(stroke_layer, dtype=np.float32) / 255.0, sigma=0.6)
            ink_gray = float(rng.uniform(0.18, 0.48))
            arr = np.clip(arr * (1.0 - mask) + ink_gray * mask, 0.0, 1.0)
        elif kind == "misalignment":
            shift = float(level)
            if shift > 0.0:
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                tx = shift * math.cos(ang)
                ty = shift * math.sin(ang)
                im = Image.fromarray((arr * 255.0).astype(np.uint8), mode="L")
                fill = int(np.clip(np.percentile(arr, 85), 0.7, 1.0) * 255)
                im = im.transform(
                    (w, h),
                    Image.Transform.AFFINE,
                    (1.0, 0.0, -tx, 0.0, 1.0, -ty),
                    resample=Image.Resampling.BILINEAR,
                    fillcolor=fill,
                )
                arr = np.asarray(im, dtype=np.float32) / 255.0
        else:
            raise ValueError(f"Unknown stress degradation kind: {kind}")
        out[i, 0] = (arr - 0.5) / 0.5
    return out


def inject_unknown_cells_with_subtypes(
    labels: np.ndarray,
    rng: np.random.Generator,
    *,
    prob: float = 0.05,
    only_subtype: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Copy label grid, flip non-start/goal cells to UNKNOWN, record subtype index (-1=known)."""
    out = labels.copy()
    sub_grid = np.full(out.shape, -1, dtype=np.int64)
    only_idx = REJECTION_SUBTYPES.index(only_subtype) if only_subtype is not None else None
    h, w = out.shape
    for r in range(h):
        for c in range(w):
            if out[r, c] in (SketchClass.START, SketchClass.GOAL):
                continue
            if rng.random() < prob:
                out[r, c] = SketchClass.UNKNOWN
                sub_grid[r, c] = (
                    only_idx
                    if only_idx is not None
                    else int(rng.integers(0, len(REJECTION_SUBTYPES)))
                )
    return out, sub_grid


def inject_unknown_cells(
    labels: np.ndarray,
    rng: np.random.Generator,
    *,
    prob: float = 0.05,
) -> np.ndarray:
    """Copy label grid and flip a small fraction of non-start/goal cells to UNKNOWN."""
    out, _ = inject_unknown_cells_with_subtypes(labels, rng, prob=prob)
    return out


def hazard_directions_from_map(spec: MapSpec) -> dict[tuple[int, int], str]:
    """Extract initial arrow direction per hazard cell for rendering."""
    out: dict[tuple[int, int], str] = {}
    for hz in spec.hazards:
        r0, c0 = hz.path[hz.start_index]
        if len(hz.path) < 2:
            out[(r0, c0)] = "right"
            continue
        r1, c1 = hz.position_and_state_after(1)[0]
        dr, dc = r1 - r0, c1 - c0
        out[(r0, c0)] = {(-1, 0): "up", (1, 0): "down", (0, -1): "left", (0, 1): "right"}.get(
            (dr, dc), "right"
        )
    return out


class OnTheFlySketchCellDataset(Dataset[tuple[np.ndarray, int]]):
    """Streaming on-the-fly cell dataset with disjoint font cache and fresh stochastic aug."""

    def __init__(
        self,
        maps: Sequence[MapSpec],
        *,
        samples_per_epoch: int,
        cell_px: int = 48,
        seed: int = 0,
        balanced: bool = True,
        unknown_prob: float = 1.0 / 9.0,
        apply_aug: bool = True,
        crop_jitter: bool = False,
        stray_mark_aug: bool = False,
        fonts: Sequence[str] = (DEFAULT_FALLBACK_FONT,),
        cache: GlyphMaskCache | None = None,
        split: str = "train",
        exclude_subtype: str | None = None,
    ) -> None:
        self.maps = list(maps)
        self.samples_per_epoch = samples_per_epoch
        self.cell_px = cell_px
        self.seed = seed
        self.epoch = 0
        self.balanced = balanced
        self.unknown_prob = unknown_prob
        self.apply_aug = apply_aug
        self.crop_jitter = crop_jitter
        self.stray_mark_aug = stray_mark_aug
        self.fonts = tuple(fonts)
        self.cache = cache
        self.split = split
        self.exclude_subtype = exclude_subtype
        self.label_grids = [map_spec_to_label_grid(m) for m in self.maps]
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

        font_path = str(self.fonts[int(rng.integers(0, len(self.fonts)))])
        cell = render_single_cell(
            cls,
            cell_px=self.cell_px,
            rng=rng,
            apply_aug=self.apply_aug,
            crop_jitter=self.crop_jitter,
            stray_mark_aug=self.stray_mark_aug,
            font_path=font_path,
            cache=self.cache,
            split=self.split,
            exclude_subtype=self.exclude_subtype,
        )
        return cell, cls
