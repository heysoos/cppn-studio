"""Where a training step looks.

By default a step evaluates the layer on an even grid over the whole canvas. Two other ways,
both asked for in the training settings:

- a grid fitted to the part of the canvas the targets cover (`focus`), so the same number of
  pixels looks at that part more closely;
- points scattered over that part, more of them where the targets have detail (`detail`,
  `density`, `draw`), each compared with the target read at the very same place (`to_document`
  for the network, `read` for the target).

Positions here are in pixels of a grid: (x, y), with a pixel's centre at +0.5.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..document.model import Canvas
from ..net.coords import Region, canvas_region, subregion

MAX_ZOOM = 8.0  # a fitted grid looks at most this many times closer than the whole-canvas grid
FLOOR = 0.05  # at full emphasis, flat parts of a target still get this share of an even spread


def focus(canvas: Canvas, cover: torch.Tensor, width: int, height: int, max_zoom: float = MAX_ZOOM) -> tuple[Region, tuple[int, int, int, int] | None]:
    """The grid for the part of the canvas `cover` marks, its long side about that of a
    `width` x `height` grid over the whole canvas.

    `cover` is (h, w) bool on any grid over the whole canvas. Returns the region and
    (whole width, whole height, x0, y0): the region is that rectangle of a grid of the whole
    canvas at the closer scale, so its pixels are pixels of that grid. None with the whole-canvas
    region when there is nothing to fit to, or the targets cover everything."""
    whole = canvas_region(canvas, width, height)
    if not bool(cover.any()):
        return whole, None
    ch, cw = cover.shape
    xs = torch.nonzero(cover.any(dim=0)).flatten()
    ys = torch.nonzero(cover.any(dim=1)).flatten()
    # the box as fractions of the canvas, with a pixel of that grid to spare on every side
    fx0, fx1 = max(0, int(xs[0]) - 1) / cw, min(cw, int(xs[-1]) + 2) / cw
    fy0, fy1 = max(0, int(ys[0]) - 1) / ch, min(ch, int(ys[-1]) + 2) / ch
    if fx0 == 0 and fy0 == 0 and fx1 == 1 and fy1 == 1:
        return whole, None
    zoom = min(max_zoom, max(width, height) / max((fx1 - fx0) * width, (fy1 - fy0) * height))
    wv, hv = round(width * zoom), round(height * zoom)
    x0, y0 = math.floor(fx0 * wv), math.floor(fy0 * hv)
    w = max(2, min(wv, math.ceil(fx1 * wv)) - x0)
    h = max(2, min(hv, math.ceil(fy1 * hv)) - y0)
    x0, y0 = min(x0, wv - w), min(y0, hv - h)
    return subregion(canvas_region(canvas, wv, hv), x0, y0, w, h), (wv, hv, x0, y0)


def detail(picture: torch.Tensor) -> torch.Tensor:
    """(H, W, C) -> (H, W): how much the picture changes around each pixel, smoothed a little
    so the surroundings of an edge count too."""
    p = picture.permute(2, 0, 1)[None]
    across = F.pad((p[..., :, 1:] - p[..., :, :-1]).abs(), (0, 1, 0, 0))
    down = F.pad((p[..., 1:, :] - p[..., :-1, :]).abs(), (0, 0, 0, 1))
    change = (across + down).mean(dim=1, keepdim=True)
    k = max(3, (min(picture.shape[:2]) // 16) | 1)
    return F.avg_pool2d(change, k, stride=1, padding=k // 2, count_include_pad=False)[0, 0]


def density(cover: torch.Tensor, detail_map: torch.Tensor, emphasis: float) -> torch.Tensor:
    """(H, W): how likely a point is to land on each pixel. Nothing outside `cover`; inside it,
    `emphasis` 0 spreads points evenly and 1 follows the detail (flat parts keep a small share)."""
    cover = cover.to(detail_map.dtype)
    e = (1.0 - FLOOR) * min(1.0, max(0.0, emphasis))
    mean = (detail_map * cover).sum() / cover.sum().clamp_min(1e-8)
    return cover * ((1.0 - e) + e * detail_map / mean.clamp_min(1e-8))


def draw(density_map: torch.Tensor, n: int) -> torch.Tensor:
    """(n, 2) positions drawn from the density: a pixel by its share, then anywhere inside it."""
    h, w = density_map.shape
    flat = density_map.flatten()
    if not bool(flat.sum() > 0):
        flat = torch.ones_like(flat)
    index = torch.multinomial(flat, n, replacement=True)
    cell = torch.stack([index % w, index // w], dim=1).to(torch.float32)
    return cell + torch.rand(n, 2, device=density_map.device)


def to_document(region: Region, points: torch.Tensor) -> torch.Tensor:
    """Positions on the region's grid -> document coordinates, as region_grid gives for pixel centres."""
    dx = (region.x1 - region.x0) / region.width
    dy = (region.y1 - region.y0) / region.height
    xy = points.to(torch.float64) * torch.tensor([dx, dy], dtype=torch.float64, device=points.device)
    return (xy + torch.tensor([region.x0, region.y0], dtype=torch.float64, device=points.device)).to(torch.float32)


def read(planes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """(H, W, C) read at (n, 2) positions -> (n, C): the pixel's value at its centre, a blend of
    the nearest pixels in between."""
    h, w = planes.shape[:2]
    grid = (points / torch.tensor([w, h], dtype=points.dtype, device=points.device)) * 2.0 - 1.0
    out = F.grid_sample(planes.permute(2, 0, 1)[None], grid[None, :, None, :], mode="bilinear", padding_mode="border", align_corners=False)
    return out[0, :, :, 0].T


def place(density: torch.Tensor, sizes: list[int]) -> list[tuple[int, int, int]]:
    """Put square windows on a (H, W) map so that no two overlap, each more likely where the map
    has more inside it. `sizes` are their sides in cells; the largest are placed first, and one
    larger than the map is cut down to it. A window that no longer fits anywhere without
    overlapping, or would cover nothing the map asks for, is left out.

    Returns (x, y, side) of each placed window: its top-left cell and its side."""
    h, w = density.shape
    asked = density[None, None].to(torch.float32)
    taken = torch.zeros(1, 1, h, w, device=density.device)
    placed = []
    for k in sorted((min(int(side), h, w) for side in sizes), reverse=True):
        if k < 1:
            continue
        inside = F.avg_pool2d(asked, k, stride=1)[0, 0]  # what a window with its corner here would hold
        clear = F.max_pool2d(taken, k, stride=1)[0, 0] == 0  # and whether it would touch one already placed
        score = inside * clear
        if not bool(score.sum() > 0):
            continue
        at = int(torch.multinomial(score.flatten(), 1))
        y, x = divmod(at, score.shape[1])
        taken[0, 0, y : y + k, x : x + k] = 1.0
        placed.append((x, y, k))
    return placed


def patch_points(boxes: torch.Tensor, size: int) -> torch.Tensor:
    """The pixel centres of patches of `size` x `size` pixels, each filling its box (K, 4) of
    x0, y0, x1, y1 in document coordinates: (K, size, size, 2)."""
    k = boxes.shape[0]
    along = (torch.arange(size, dtype=torch.float32, device=boxes.device) + 0.5) / size
    xs = boxes[:, 0, None, None] + along[None, None, :] * (boxes[:, 2] - boxes[:, 0])[:, None, None]
    ys = boxes[:, 1, None, None] + along[None, :, None] * (boxes[:, 3] - boxes[:, 1])[:, None, None]
    return torch.stack([xs.expand(k, size, size), ys.expand(k, size, size)], dim=-1)


def inside(points: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """(n, 2) points and a closed outline (m, 2) -> (n,): 1 for a point inside it, else 0, by
    the even-odd rule: inside when a ray from it crosses the outline an odd number of times."""
    a, b = shape, torch.roll(shape, -1, dims=0)  # each edge, from a to b
    px, py = points[:, None, 0], points[:, None, 1]
    spans = (a[None, :, 1] > py) != (b[None, :, 1] > py)  # the edge reaches past the point's height
    dy = torch.where(spans, b[None, :, 1] - a[None, :, 1], torch.ones_like(py))
    at = a[None, :, 0] + (py - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) / dy
    crossings = (spans & (px < at)).sum(dim=1)
    return (crossings % 2).to(points.dtype)


def to_grid(region: Region, xy: torch.Tensor) -> torch.Tensor:
    """Document coordinates -> positions on the region's grid: the reverse of to_document."""
    dx = (region.x1 - region.x0) / region.width
    dy = (region.y1 - region.y0) / region.height
    origin = torch.tensor([region.x0, region.y0], dtype=xy.dtype, device=xy.device)
    return (xy - origin) / torch.tensor([dx, dy], dtype=xy.dtype, device=xy.device)


def pyramid(planes: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """(H, W, C) and copies of it at half, a quarter... of the size, each pixel the mean of the four under it."""
    out, p = [planes], planes.permute(2, 0, 1)[None]
    for _ in range(levels - 1):
        p = F.avg_pool2d(p, 2)
        out.append(p[0].permute(1, 2, 0))
    return out


def level(ratio: float, levels: int) -> int:
    """Which copy of a pyramid to read when a patch's pixels are `ratio` times the size of the
    full copy's: the finest one whose pixels are not smaller than half the patch's."""
    return min(levels - 1, max(0, int(math.floor(math.log2(max(ratio, 1.0))))))
