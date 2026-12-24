"""The Map goal (prototype): one quality of the layer follows one quality of the target.

Both pictures are turned into a map of one number a pixel (how light, how busy, how red...), and the
loss is 1 - their correlation: only the pattern of highs and lows counts, so the layer keeps its
own levels, colours and character. The trials behind the numbers here are in the commits before this.

Pictures are straight-alpha (H, W, 4) in [0, 1]. Sizes are shares of the picture's short side.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

FEATURES = ("brightness", "colour", "saturation", "a", "edges", "detail", "r", "g", "b")
# The size edges and detail are read at. Detail is read finer: at the size edges take, the pattern
# comes out as coarse as a letter's strokes and the letters cannot be read.
SCALE = {"edges": 0.01, "detail": 0.004}
# How much the layer's map has to vary (its standard deviation) for its correlation to count in
# full. Correlation alone is blind to contrast: a pattern too faint to see would be a perfect match.
FLOOR = {"edges": 0.02, "detail": 0.02}
FLOOR_LEVEL = 0.05  # the rest: levels from 0 to 1
FLAT = 1e-4  # the target's own floor: only against dividing by nothing


def kernel(sigma: float, order: int, like: torch.Tensor) -> torch.Tensor:
    """A Gaussian of `sigma` pixels, or its first or second derivative (`order`)."""
    n = max(1, math.ceil(3 * sigma))
    x = torch.arange(-n, n + 1, dtype=like.dtype, device=like.device)
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    if order == 2:
        g = (x**2 / sigma**2 - 1) / sigma**2 * g
        return g - g.mean()  # cut off at 3 sigma it does not quite sum to 0: flat parts must
    return g if order == 0 else x / sigma**2 * g


def _filter(planes: torch.Tensor, sigma: float, dx: int = 0, dy: int = 0) -> torch.Tensor:
    """(C, H, W) under a Gaussian of `sigma` pixels, or its derivative across (dx) or down (dy). Edges repeat."""
    kx, ky = kernel(sigma, dx, planes), kernel(sigma, dy, planes)
    n = len(kx) // 2
    p = planes[:, None]
    p = F.conv2d(F.pad(p, (n, n, 0, 0), mode="replicate"), kx[None, None, None, :])
    p = F.conv2d(F.pad(p, (0, 0, n, n), mode="replicate"), ky[None, None, :, None])
    return p[:, 0]


def feature(rgba: torch.Tensor, kind: str) -> torch.Tensor:
    """(H, W, 4) -> (H, W): how much of `kind` there is at each pixel."""
    if kind in ("r", "g", "b", "a"):
        return rgba[..., "rgba".index(kind)]
    if kind == "saturation":
        return rgba[..., :3].amax(-1) - rgba[..., :3].amin(-1)
    if kind == "colour":  # from cyan (-1) to red (1)
        return rgba[..., 0] - (rgba[..., 1] + rgba[..., 2]) / 2
    y = rgba[..., :3].mean(-1)  # as every other goal reads brightness
    if kind == "brightness":
        return y
    s = max(0.6, SCALE[kind] * min(y.shape))
    if kind == "edges":  # how much the picture changes over one sigma, in brightness or in opacity
        planes = torch.stack([y, rgba[..., 3]])
        gx, gy = _filter(planes, s, dx=1) * s, _filter(planes, s, dy=1) * s
        return torch.sqrt(gx**2 + gy**2 + 1e-8).amax(0)
    if kind == "detail":  # the contrast of the fine pattern around a pixel; not its square, which is all peaks
        band = _filter(y[None], s) - _filter(y[None], 2 * s)
        return torch.sqrt(_filter(band**2, 2 * s)[0] + 1e-6)
    raise ValueError(f"unknown map feature {kind!r}")


def target_map(image: torch.Tensor, kind: str) -> dict:
    """The target's side, worked out once: its map, and where it counts (None: everywhere). Opacity and
    edges are read off the target's own transparency, so there its empty parts count too. The
    opacity of a target that is solid everywhere is read from its brightness, as the image goal does."""
    solid = float(image[..., 3].min()) > 0.999
    seen = torch.cat([image[..., :3] * image[..., 3:4], image[..., 3:4]], dim=-1)
    m = feature(seen, "brightness" if kind == "a" and solid else kind)
    return {"map": m, "where": None if solid or kind in ("a", "edges") else image[..., 3]}


def correlation(a, b, weight=None, floor: float = 0.0) -> torch.Tensor:
    """Weighted Pearson correlation of two (H, W) maps; `floor` is the spread `b` needs to count in full."""
    w = torch.ones_like(a) if weight is None else weight
    w = w / w.sum().clamp_min(1e-8)
    da, db = a - (w * a).sum(), b - (w * b).sum()
    va, vb = (w * da * da).sum(), (w * db * db).sum()
    return (w * da * db).sum() / torch.sqrt((va + FLAT**2) * (vb + floor**2 + 1e-12))


def local_correlation(a, b, sigma: float, weight=None, floor: float = 0.0) -> torch.Tensor:
    """The mean of the correlations in Gaussian neighbourhoods all over the picture, each counting by how
    much the target varies there: its flat parts have no say."""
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
    return (r * votes).sum() / votes.sum().clamp_min(1e-8)


def map_loss(rgba: torch.Tensor, target: dict, o, weight=None) -> torch.Tensor:
    """0 when the layer's `map_to` follows the target's map exactly, 1 when it does not, 2 when it does the opposite."""
    where = target["where"]
    w = where if weight is None else weight if where is None else where * weight
    a, b = target["map"], feature(rgba, o.map_to)
    floor = FLOOR.get(o.map_to, FLOOR_LEVEL)
    r = local_correlation(a, b, max(1.0, o.map_size / 2 * min(a.shape)), w, floor) if o.map_local else correlation(a, b, w, floor)
    return 1.0 + r if o.map_invert else 1.0 - r
