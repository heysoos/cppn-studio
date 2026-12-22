"""Prototype of the Map goal: "the target's ___ drives the layer's ___", scored by correlation.

Pictures are straight-alpha (H, W, 4) in [0, 1]. Sizes are shares of the picture's short side.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..color import parse_hex

FEATURES = ("r", "g", "b", "a", "brightness", "saturation", "colour", "edges", "detail", "direction")
SCALED = ("edges", "detail", "direction")
SIGN_STEPS = 1  # "either", locked: the steps the sign is chosen from
SMOOTH = 0.05  # |r| is rounded off below about this
# How much a map has to vary (its standard deviation) before its correlation counts in full. Correlation
# alone is blind to contrast: a texture too faint to see would score 1.
FLOOR = {"brightness": 0.05, "saturation": 0.05, "colour": 0.05, "edges": 0.02, "detail": 0.02, "r": 0.05, "g": 0.05, "b": 0.05, "a": 0.05}
FLAT = 1e-4  # the target's own floor: only against dividing by nothing


def _luma(rgba):
    return rgba[..., :3].mean(-1)  # as every other goal reads brightness


def _kernel(sigma: float, order: int, like: torch.Tensor) -> torch.Tensor:
    n = max(1, math.ceil(3 * sigma))
    x = torch.arange(-n, n + 1, dtype=like.dtype, device=like.device)
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return g if order == 0 else x / sigma**2 * g


def _filter(planes: torch.Tensor, sigma: float, dx: int = 0, dy: int = 0) -> torch.Tensor:
    """(C, H, W) under a Gaussian of `sigma` pixels, or its derivative across (dx) or down (dy). Edges repeat."""
    kx, ky = _kernel(sigma, dx, planes), _kernel(sigma, dy, planes)
    n = len(kx) // 2
    p = planes[:, None]
    p = F.conv2d(F.pad(p, (n, n, 0, 0), mode="replicate"), kx[None, None, None, :])
    p = F.conv2d(F.pad(p, (0, 0, n, n), mode="replicate"), ky[None, None, :, None])
    return p[:, 0]


def _sigma(plane: torch.Tensor, scale: float) -> float:
    return max(0.6, scale * min(plane.shape[-2:]))


def _gradient(planes, sigma):
    """How much the picture changes over one sigma, across and down."""
    return _filter(planes, sigma, dx=1) * sigma, _filter(planes, sigma, dy=1) * sigma


def feature(rgba: torch.Tensor, kind: str, scale: float = 0.01, colour: str = "#ff0000") -> torch.Tensor:
    """(H, W, 4) -> (H, W). "direction" gives (3, H, W): cos and sin of twice the angle, and the strength."""
    if kind in ("r", "g", "b", "a"):
        return rgba[..., "rgba".index(kind)]
    if kind == "brightness":
        return _luma(rgba)
    if kind == "saturation":
        return rgba[..., :3].amax(-1) - rgba[..., :3].amin(-1)
    if kind == "colour":
        r, g, b = rgba[..., 0], rgba[..., 1], rgba[..., 2]
        cr, cg, cb = parse_hex(colour)
        ref = (cr - (cg + cb) / 2, math.sqrt(3) / 2 * (cg - cb))
        size = max(math.hypot(*ref), 1e-6)
        return ((r - (g + b) / 2) * ref[0] + math.sqrt(3) / 2 * (g - b) * ref[1]) / size
    y = _luma(rgba)
    s = _sigma(y, scale)
    if kind == "edges":
        gx, gy = _gradient(torch.stack([y, rgba[..., 3]]), s)
        return torch.sqrt(gx**2 + gy**2 + 1e-8).amax(0)
    if kind == "detail":  # RMS contrast, not its square: the square is all peaks, and correlation follows peaks
        band = _filter(y[None], s) - _filter(y[None], 2 * s)
        return torch.sqrt(_filter(band**2, 2 * s)[0] + 1e-6)
    if kind == "direction":
        gx, gy = _gradient(y[None], s)
        jxx, jyy, jxy = _filter(torch.cat([gx * gx, gy * gy, gx * gy]), 2 * s)
        c, d = jxx - jyy, 2 * jxy
        size = torch.sqrt(c * c + d * d + 1e-12)
        return torch.stack([c, d, size])
    raise ValueError(f"unknown map feature {kind!r}")


def target_key(o) -> tuple:
    return (o.map_from, o.map_scale, o.map_from_colour, o.map_to == "direction")


def target_maps(image: torch.Tensor, o) -> dict:
    """The target's side, worked out once: its map, and where it counts. A target's transparency is
    what is read when the map is alpha or edges, so there every pixel counts."""
    seen = torch.cat([image[..., :3] * image[..., 3:4], image[..., 3:4]], dim=-1)
    m = feature(seen, o.map_from, o.map_scale, o.map_from_colour)
    everywhere = o.map_from in ("a", "edges") or float(image[..., 3].min()) > 0.999
    return {"map": m, "where": None if everywhere else image[..., 3]}


def correlation(a, b, weight=None, floor: float = 0.0) -> torch.Tensor:
    """Weighted Pearson correlation of two (H, W) maps; `floor` is the spread `b` needs to score in full."""
    w = torch.ones_like(a) if weight is None else weight
    w = w / w.sum().clamp_min(1e-8)
    da, db = a - (w * a).sum(), b - (w * b).sum()
    va, vb = (w * da * da).sum(), (w * db * db).sum()
    return (w * da * db).sum() / torch.sqrt((va + FLAT**2) * (vb + floor**2 + 1e-12))


def local_correlation(a, b, sigma: float, weight=None, floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Correlation in Gaussian neighbourhoods all over the picture, and how much each one counts: by the
    target map's spread there, so flat parts of the target have no vote."""
    w = torch.ones_like(a) if weight is None else weight
    planes = torch.stack([w, w * a, w * b, w * a * a, w * b * b, w * a * b])
    k = min(int(sigma / 2), min(a.shape) // 8)
    if k > 1:  # the averages are as smooth as the window: work them out on a grid that much coarser
        planes, sigma = F.avg_pool2d(planes[None], k, ceil_mode=True, count_include_pad=False)[0], sigma / k
    planes = _filter(planes, sigma)
    w = planes[0]
    ma, mb, aa, bb, ab = planes[1:] / w.clamp_min(1e-6)
    va, vb, cov = (aa - ma * ma).clamp_min(0), (bb - mb * mb).clamp_min(0), ab - ma * mb
    r = cov / torch.sqrt((va + FLAT**2) * (vb + floor**2 + 1e-8))
    votes = torch.sqrt(va) * w
    return r, votes / votes.sum().clamp_min(1e-8)


def signed(r: torch.Tensor, sign: float | None) -> torch.Tensor:
    return torch.sqrt(r * r + SMOOTH**2) - SMOOTH if sign is None else sign * r


def score(rgba: torch.Tensor, target: dict, o, weight=None, sign: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(the score, the plain correlation): how strongly the picture's map follows the target's."""
    where = target["where"]
    w = where if weight is None else weight if where is None else where * weight
    a, b = target["map"], feature(rgba, o.map_to, o.map_scale, o.map_to_colour)
    if o.map_to == "direction":
        strength = torch.sqrt(a[2])
        strength = strength if w is None else strength * w
        size = torch.sqrt(b[0] ** 2 + b[1] ** 2 + (o.map_floor * FLOOR["edges"]) ** 4 + 1e-14)
        same = (a[0] * b[0] + a[1] * b[1]) / (a[2] * size)
        r = (strength * same).sum() / strength.sum().clamp_min(1e-8)
        return signed(r, sign), r
    floor = o.map_floor * FLOOR[o.map_to]
    if o.map_reach == "global":
        r = correlation(a, b, w, floor)
        return signed(r, sign), r
    each, votes = local_correlation(a, b, max(1.0, o.map_window / 2 * min(a.shape)), w, floor)
    r = (each * votes).sum()
    if sign is None and o.map_either == "window":
        return (signed(each, None) * votes).sum(), r
    return signed(r, sign), r
