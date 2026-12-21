"""Brush strokes on rasters: a layer's mask, or the pixels of an image (paint) layer.

A stroke is a polyline in the raster's pixel coordinates. With a `tip` it is dabs of that tip
stamped along the line (see tips.py), `flow` per dab. Without one it is the original line brush,
kept for commands that name no tip: coverage is 1 along the line and falls to 0 at `radius`;
`feather` (0 to 1) is how much of the radius that falloff takes. Either way `opacity` caps the
whole stroke.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from cppn_studio.paint import tips

PAINT_LONG_SIDE = 2048  # long side, in pixels, of the rasters the app makes for painting
MAX_POINTS = 4000
SMALL_TIP = 64  # a tip under this radius, in pixels, is stamped on the CPU: a stroke of it is thousands of tiny dabs, each a call to the graphics card


def blank_size(canvas_aspect: float) -> tuple[int, int]:
    """(width, height) of a new paintable raster covering the canvas."""
    if canvas_aspect >= 1:
        return PAINT_LONG_SIDE, max(1, round(PAINT_LONG_SIDE / canvas_aspect))
    return max(1, round(PAINT_LONG_SIDE * canvas_aspect)), PAINT_LONG_SIDE


def stroke_coverage(height: int, width: int, points, radius: float, feather: float, device="cpu", window=None) -> torch.Tensor:
    """(height, width) coverage in [0, 1] of a stroke; `window` (x0, y0, x1, y1) limits it to that part."""
    x0, y0, x1, y1 = window or (0, 0, width, height)
    pts = torch.as_tensor(points, dtype=torch.float32, device=device).reshape(-1, 2)
    ys = torch.arange(y0, y1, dtype=torch.float32, device=device) + 0.5
    xs = torch.arange(x0, x1, dtype=torch.float32, device=device) + 0.5
    py, px = torch.meshgrid(ys, xs, indexing="ij")
    d2 = (px - pts[0, 0]) ** 2 + (py - pts[0, 1]) ** 2
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        length2 = float(ab @ ab)
        if length2 < 1e-12:
            continue
        t = (((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / length2).clamp(0, 1)
        d2 = torch.minimum(d2, (px - (a[0] + t * ab[0])) ** 2 + (py - (a[1] + t * ab[1])) ** 2)
    soft = max(radius * min(1.0, max(0.0, feather)), 1.0)  # at least a pixel, so hard edges are not jagged
    c = ((radius - d2.sqrt()) / soft + (0.5 if soft <= 1.0 else 0.0)).clamp(0, 1)
    return c * c * (3 - 2 * c) if soft > 1.0 else c


def stroke_window(height: int, width: int, points, radius: float) -> tuple[int, int, int, int] | None:
    """The part of the raster a stroke can touch, or None when it misses it entirely."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    pad = radius + 2
    x0, y0 = max(0, math.floor(pts[:, 0].min() - pad)), max(0, math.floor(pts[:, 1].min() - pad))
    x1, y1 = min(width, math.ceil(pts[:, 0].max() + pad)), min(height, math.ceil(pts[:, 1].max() + pad))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _coverage(shape: tuple[int, int], points, radius: float, feather: float, device, tip, flow: float, seed: int):
    """The stroke's window on the raster and its coverage there, or None when it misses the raster."""
    if tip is None:
        window = stroke_window(*shape, points, radius)
        return (window, stroke_coverage(*shape, points, radius, feather, device, window).cpu().numpy()) if window else None
    device = "cpu" if radius < SMALL_TIP else device
    window = tips.stroke_window(*shape, points, radius, tip)
    return (window, tips.stamp_coverage(*shape, points, radius, tip, flow, seed, device, window).cpu().numpy()) if window else None


def _clipped(cov: np.ndarray, window, clip) -> np.ndarray:
    """`cov` on `window` times `clip`: an (H, W) array from 0 to 1, or a function of the window that
    gives that part of it (so a large raster's clip is never worked out whole)."""
    if clip is None:
        return cov
    x0, y0, x1, y1 = window
    return cov * (clip(window) if callable(clip) else clip[y0:y1, x0:x1])


def paint_grey(grey: np.ndarray, points, radius: float, feather: float, opacity: float, value: float, device="cpu", tip=None, flow: float = 1.0, seed: int = 0, clip=None, hit=None) -> np.ndarray:
    """A copy of an (H, W) uint8 raster with the stroke painted toward `value` (0 to 1).
    `clip` (see _clipped), from 0 to 1, keeps the stroke inside a selection and the canvas. `hit`,
    as for paint_rgba."""
    out = grey.copy()
    if hit is None:
        hit = _coverage(grey.shape, points, radius, feather, device, tip, flow, seed)
    if not hit:
        return out
    (x0, y0, x1, y1), cov = hit
    cov = _clipped(cov * opacity, (x0, y0, x1, y1), clip)
    touched = torch.from_numpy(cov > 0)  # only the pixels the stroke reaches: the rest stay as they are
    cov = torch.from_numpy(np.ascontiguousarray(cov, np.float32))[touched]
    window = torch.from_numpy(out)[y0:y1, x0:x1]  # (torch, for its threads: out is changed through it)
    part = window[touched].float() / 255.0
    window[touched] = ((part + (value - part) * cov) * 255.0).round().to(torch.uint8)
    return out


def paint_rgba(rgba: np.ndarray, points, radius: float, feather: float, opacity: float, colour, erase: bool, device="cpu", tip=None, flow: float = 1.0, seed: int = 0, clip=None, hit=None) -> np.ndarray:
    """A copy of an (H, W, 4) uint8 straight-alpha raster with the stroke painted in, or erased from it.
    `hit`, if given, is the stroke's coverage already worked out, ((x0, y0, x1, y1), window), or False
    for none: then `points` and `radius` are not used."""
    out = rgba.copy()
    if hit is None:
        hit = _coverage(rgba.shape[:2], points, radius, feather, device, tip, flow, seed)
    if not hit:
        return out
    (x0, y0, x1, y1), cov = hit
    cov = _clipped(cov, (x0, y0, x1, y1), clip)
    touched = torch.from_numpy(cov > 0)  # only the pixels the stroke reaches: the rest stay as they are
    a = (torch.from_numpy(np.ascontiguousarray(cov, np.float32))[touched] * opacity)[:, None]
    window = torch.from_numpy(out)[y0:y1, x0:x1]  # (torch, for its threads: out is changed through it)
    part = window[touched].float() / 255.0
    rgb, alpha = part[:, :3], part[:, 3:4]
    if erase:
        alpha = alpha * (1 - a)
    else:
        new_alpha = a + alpha * (1 - a)
        rgb = (torch.tensor(colour, dtype=torch.float32) * a + rgb * alpha * (1 - a)) / new_alpha.clamp(min=1e-6)
        alpha = new_alpha
    window[touched] = (torch.cat([rgb, alpha], dim=1).clamp(0, 1) * 255.0).round().to(torch.uint8)
    return out
