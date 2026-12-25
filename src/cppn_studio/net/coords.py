"""Regions: a document-space rectangle plus a pixel size.

Document space: y in [-1, 1] (row 0 is y = -1), x in [-aspect, aspect]. Pixels are sampled at
their centres. Positions are computed in float64 and cast to float32 last, so a pixel's
coordinate does not depend on which region (viewport, tile, crop) contains it.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch

from ..document.model import Canvas, Transform


@dataclass(frozen=True)
class Region:
    x0: float
    y0: float
    x1: float
    y1: float
    width: int
    height: int


def canvas_region(canvas: Canvas, width: int | None = None, height: int | None = None) -> Region:
    aspect = canvas.width_px / canvas.height_px
    return Region(
        -aspect,
        -1.0,
        aspect,
        1.0,
        canvas.width_px if width is None else width,
        canvas.height_px if height is None else height,
    )


def read_region(canvas: Canvas) -> Region:
    """What effects may read: the canvas, and what was cropped off it (Canvas.reach). Its size in pixels is the canvas's."""
    c = canvas_region(canvas)
    if canvas.reach is None:
        return c
    x0, y0, x1, y1 = canvas.reach
    return Region(min(c.x0, x0), min(c.y0, y0), max(c.x1, x1), max(c.y1, y1), c.width, c.height)


def pixel_size(region: Region) -> float:
    return (region.x1 - region.x0) / region.width


def subregion(region: Region, px0: int, py0: int, w: int, h: int) -> Region:
    dx = (region.x1 - region.x0) / region.width
    dy = (region.y1 - region.y0) / region.height
    return Region(
        region.x0 + px0 * dx,
        region.y0 + py0 * dy,
        region.x0 + (px0 + w) * dx,
        region.y0 + (py0 + h) * dy,
        w,
        h,
    )


def iter_tiles(region: Region, tile: int) -> Iterator[tuple[int, int, Region]]:
    """Yield (px0, py0, subregion) in row-major order; edge tiles are smaller."""
    for py0 in range(0, region.height, tile):
        h = min(tile, region.height - py0)
        for px0 in range(0, region.width, tile):
            w = min(tile, region.width - px0)
            yield px0, py0, subregion(region, px0, py0, w, h)


def region_grid(region: Region, device) -> torch.Tensor:
    """(H, W, 2) float32 pixel-centre coordinates; [..., 0] is x and [..., 1] is y."""
    dx = (region.x1 - region.x0) / region.width
    dy = (region.y1 - region.y0) / region.height
    xs = region.x0 + (torch.arange(region.width, dtype=torch.float64) + 0.5) * dx
    ys = region.y0 + (torch.arange(region.height, dtype=torch.float64) + 0.5) * dy
    # only the two axes are worked out in double and sent to the device: the grid is filled in there
    xs, ys = (axis.to(torch.float32).to(device) for axis in (xs, ys))
    return torch.stack([xs.unsqueeze(0).expand(region.height, -1), ys.unsqueeze(1).expand(-1, region.width)], dim=-1)


def to_layer_space(xy: torch.Tensor, t: Transform) -> torch.Tensor:
    """Inverse of the layer transform: diag(1/scale_x, 1/scale_y) @ R(-rotation) @ (xy - (tx, ty))."""
    sx, sy = t.scale_x, t.scale_y
    if t.tx == 0.0 and t.ty == 0.0 and t.rotation == 0.0 and sx == 1.0 and sy == 1.0:
        return xy
    x = xy[..., 0] - t.tx
    y = xy[..., 1] - t.ty
    if t.rotation != 0.0:
        c, s = math.cos(-t.rotation), math.sin(-t.rotation)
        x, y = c * x - s * y, s * x + c * y
    return torch.stack([x / sx, y / sy], dim=-1)


def from_layer_space(xy: torch.Tensor, t: Transform) -> torch.Tensor:
    """The layer transform itself: layer points (..., 2) to document points."""
    x, y = xy[..., 0] * t.scale_x, xy[..., 1] * t.scale_y
    if t.rotation != 0.0:
        c, s = math.cos(t.rotation), math.sin(t.rotation)
        x, y = c * x - s * y, s * x + c * y
    return torch.stack([x + t.tx, y + t.ty], dim=-1)


def place_affine(t: Transform) -> list[float]:
    """Layer point -> document point, as [a, b, c, d, e, f]: x' = a x + c y + e, y' = b x + d y + f."""
    c, s = math.cos(t.rotation), math.sin(t.rotation)
    return [c * t.scale_x, s * t.scale_x, -s * t.scale_y, c * t.scale_y, t.tx, t.ty]


def invert_affine(m: list[float]) -> list[float]:
    a, b, c, d, e, f = m
    det = a * d - b * c
    return [d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det]


def from_affine(m: list[float]) -> tuple[Transform, bool]:
    """The transform nearest a layer -> document affine, and whether it is that affine exactly (an
    affine that shears, as a stretch then a turn then another stretch can, has no transform)."""
    a, b, c, d, e, f = m
    sx = math.hypot(a, b)
    rotation = math.atan2(b, a)
    cr, sr = math.cos(rotation), math.sin(rotation)
    sy = -sr * c + cr * d  # the second column in the turned frame: (shear, sy)
    shear = cr * c + sr * d
    t = Transform(tx=e, ty=f, rotation=rotation, scale_x=sx, scale_y=sy)
    size = max(abs(sx), abs(sy), 1e-300)
    return t, abs(shear) <= 1e-9 * size


def compose(outer: Transform, inner: Transform) -> Transform:
    """The placement that applies `inner` first, then `outer` (the nearest one when they shear)."""
    if outer.uniform and inner.uniform:
        # a turn and a size each: composed exactly
        c, s = math.cos(outer.rotation), math.sin(outer.rotation)
        k = outer.scale_x
        return Transform(
            tx=outer.tx + k * (c * inner.tx - s * inner.ty),
            ty=outer.ty + k * (s * inner.tx + c * inner.ty),
            rotation=outer.rotation + inner.rotation,
            scale_x=k * inner.scale_x,
            scale_y=k * inner.scale_y,
        )
    return from_affine(compose_affine(place_affine(outer), place_affine(inner)))[0]


def composes_exactly(outer: Transform, inner: Transform) -> bool:
    """Whether compose(outer, inner) is exact (no shear lost)."""
    return (outer.uniform and inner.uniform) or from_affine(compose_affine(place_affine(outer), place_affine(inner)))[1]


def inverse(t: Transform) -> Transform:
    """The placement that undoes `t` (the nearest one when a stretched, turned `t` has none)."""
    if t.uniform:
        k = t.scale_x
        c, s = math.cos(-t.rotation), math.sin(-t.rotation)
        return Transform(tx=-(c * t.tx - s * t.ty) / k, ty=-(s * t.tx + c * t.ty) / k, rotation=-t.rotation, scale_x=1.0 / k, scale_y=1.0 / k)
    return from_affine(invert_affine(place_affine(t)))[0]


def invertible(t: Transform) -> bool:
    """Whether inverse(t) is exact."""
    return t.uniform or from_affine(invert_affine(place_affine(t)))[1]


def local_affine(t: Transform) -> list[float]:
    """The same mapping as to_layer_space, as [a, b, c, d, e, f]: x' = a x + c y + e, y' = b x + d y + f."""
    if not t.uniform:
        return invert_affine(place_affine(t))
    c, s = math.cos(-t.rotation) / t.scale_x, math.sin(-t.rotation) / t.scale_x
    return [c, s, -s, c, -(c * t.tx - s * t.ty), -(s * t.tx + c * t.ty)]


def compose_affine(outer: list[float], inner: list[float]) -> list[float]:
    """The affine that applies `inner` first, then `outer`."""
    a1, b1, c1, d1, e1, f1 = outer
    a2, b2, c2, d2, e2, f2 = inner
    return [
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    ]
