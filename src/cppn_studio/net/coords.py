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
    grid = torch.stack(
        [xs.unsqueeze(0).expand(region.height, -1), ys.unsqueeze(1).expand(-1, region.width)], dim=-1
    )
    return grid.to(device=device, dtype=torch.float32)


def to_layer_space(xy: torch.Tensor, t: Transform) -> torch.Tensor:
    """Inverse of the layer transform: R(-rotation) @ ((xy - (tx, ty)) / scale)."""
    if t.tx == 0.0 and t.ty == 0.0 and t.rotation == 0.0 and t.scale == 1.0:
        return xy
    x = (xy[..., 0] - t.tx) / t.scale
    y = (xy[..., 1] - t.ty) / t.scale
    if t.rotation == 0.0:
        return torch.stack([x, y], dim=-1)
    c, s = math.cos(-t.rotation), math.sin(-t.rotation)
    return torch.stack([c * x - s * y, s * x + c * y], dim=-1)


def compose(outer: Transform, inner: Transform) -> Transform:
    """The placement that applies `inner` first, then `outer`."""
    c, s = math.cos(outer.rotation), math.sin(outer.rotation)
    return Transform(
        tx=outer.tx + outer.scale * (c * inner.tx - s * inner.ty),
        ty=outer.ty + outer.scale * (s * inner.tx + c * inner.ty),
        rotation=outer.rotation + inner.rotation,
        scale=outer.scale * inner.scale,
    )


def inverse(t: Transform) -> Transform:
    """The placement that undoes `t`."""
    c, s = math.cos(-t.rotation), math.sin(-t.rotation)
    return Transform(tx=-(c * t.tx - s * t.ty) / t.scale, ty=-(s * t.tx + c * t.ty) / t.scale, rotation=-t.rotation, scale=1.0 / t.scale)


def local_affine(t: Transform) -> list[float]:
    """The same mapping as to_layer_space, as [a, b, c, d, e, f]: x' = a x + c y + e, y' = b x + d y + f."""
    c, s = math.cos(-t.rotation) / t.scale, math.sin(-t.rotation) / t.scale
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
