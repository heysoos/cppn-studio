"""The gradient and Laplacian terms of an image goal's mix.

Gradient compares how the two pictures change from pixel to pixel, Laplacian how that change itself
changes. Both read through a Gaussian of `sigma` pixels. Derivatives are linear, so they are taken of
the difference of the two pictures and not of each: one row pass and one column pass, whichever
terms are on. Derivatives are in units of sigma, which makes them alike at any size.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from .losses import CHARBONNIER_EPS, _mean, coarsen
from .maps import kernel

LEAST = 0.6  # pixels: a narrower Gaussian falls between them
PLAIN = 0.05  # a target varying less than this (standard deviation) is balanced as if it varied this much
MOST = 100.0  # and no term is turned up more than this: a very smooth target's edges are mostly noise


@functools.lru_cache(maxsize=32)
def kernels(sigma: float, gradient: bool, laplacian: bool, dtype, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The two passes as convolution weights: rows (passes, 1, 1, n), columns (derivatives, passes, n, 1)."""
    with torch.inference_mode(False):  # kept for training, whoever asks first
        like = torch.empty(0, dtype=dtype, device=device)
        g, d, dd = (sigma**order * kernel(sigma, order, like) for order in (0, 1, 2))
        none = torch.zeros_like(g)
        passes = [g] + [d] * gradient + [dd] * laplacian
        out = []
        if gradient:  # across: d along the row, g down the column; down: the other way round
            out += [[none, g] + [none] * laplacian, [d, none] + [none] * laplacian]
        if laplacian:  # the sum of the two second derivatives
            out += [[dd] + [none] * gradient + [g]]
        return torch.stack(passes)[:, None, None, :], torch.stack([torch.stack(o) for o in out])[..., None]


def derivatives(planes: torch.Tensor, sigma: float, gradient: bool, laplacian: bool) -> torch.Tensor:
    """(C, H, W) -> (C, D, H, W): across and down (`gradient`), then the Laplacian. Edges repeat."""
    rows, cols = kernels(sigma, gradient, laplacian, planes.dtype, planes.device)
    n = rows.shape[-1] // 2
    p = F.pad(planes[:, None], (n, n, n, n), mode="replicate")
    return F.conv2d(F.conv2d(p, rows), cols)


def _shrunk(planes: torch.Tensor, weight, sigma: float):
    """A wide Gaussian reads only coarse shapes: a smaller copy holds them, so a step's cost does not grow with it."""
    k = min(int(sigma / 2), min(planes.shape[-2:]) // 8)
    if k <= 1:
        return planes, weight, sigma
    pool = functools.partial(F.avg_pool2d, kernel_size=k, ceil_mode=True, count_include_pad=False)
    return pool(planes[None])[0], None if weight is None else pool(weight[None, None])[0, 0], sigma / k


def _sizes(diff: torch.Tensor, weight, sigma: float, error: str, gradient: bool, laplacian: bool) -> list[torch.Tensor]:
    """How large the gradient and the Laplacian of (H, W, C) are on average, those that are on."""
    planes, weight, sigma = _shrunk(diff.permute(2, 0, 1), weight, sigma)
    d = derivatives(planes, max(LEAST, sigma), gradient, laplacian)
    d = d * d if error == "squared" else torch.sqrt(d * d + CHARBONNIER_EPS**2) - CHARBONNIER_EPS
    each = d.mean(0)  # over the colours
    out = [_mean(each[0] + each[1], weight)] if gradient else []
    return out + ([_mean(each[-1], weight)] if laplacian else [])


def _copies(diff, weight, sigma: float, detail: float, scales: int):
    """The difference as Detail and Scales compare it. Each smaller copy is read at the same sigma, so its edges are twice as wide."""
    for s in range(scales):
        d = detail * 0.5**s
        small = (diff, weight) if d >= 1 else (coarsen(diff, d), None if weight is None else coarsen(weight, d))
        yield *small, max(LEAST, sigma * detail)


def gains(target: torch.Tensor, weight, sigma: float, error: str, detail: float, scales: int, gradient: bool, laplacian: bool, relative: bool) -> list[list[torch.Tensor]]:
    """What to multiply each copy's terms by so that they count about as much as the pixels do:
    the target's own spread over its own gradient or Laplacian. `relative`: the pixels are compared
    by Structure, which runs from 0 to 1 whatever the target. Worked out once for a target."""
    with torch.no_grad():
        w = torch.ones(target.shape[:2], dtype=target.dtype, device=target.device) if weight is None else weight
        middle = (target * w[..., None]).sum((0, 1)) / w.sum().clamp_min(1e-8)
        flat = w[..., None].clamp(0, 1) * (target - middle)  # its empty parts as its own mean: no edge around it
        size = flat * flat if error == "squared" else flat.abs()
        spread = _mean(size, weight).clamp_min(PLAIN**2 if error == "squared" else PLAIN)
        out = []
        for copy in _copies(flat, weight, sigma, detail, scales):
            out.append([(1.0 if relative else spread) / torch.maximum(own, spread / MOST) for own in _sizes(*copy, error, gradient, laplacian)])
        return out


def loss(diff: torch.Tensor, weight, sigma: float, error: str, detail: float, scales: int, gradient: float, laplacian: float, balance: list) -> torch.Tensor:
    """The two terms for `diff`, the layer less the target (H, W, C). `gradient` and `laplacian` are
    the mix; one at 0 is not worked out. `balance` is what `gains` gave."""
    mix = [m for m in (gradient, laplacian) if m > 0]
    total = 0.0
    for copy, gain in zip(_copies(diff, weight, sigma, detail, scales), balance):
        for m, g, size in zip(mix, gain, _sizes(*copy, error, gradient > 0, laplacian > 0)):
            total = total + m * g * size
    return total / scales


def strength(picture: torch.Tensor, sigma: float, laplacian: bool = False) -> torch.Tensor:
    """(H, W) brightness -> (H, W): how strong its gradient is (or its Laplacian), 1 for a step from
    black to white, on a square-root scale so faint edges show."""
    d = derivatives(picture[None], max(LEAST, sigma), not laplacian, laplacian)[0]
    # a step's gradient peaks at 1 / sqrt(2 pi), its Laplacian at 0.24
    size = d[0].abs() / 0.24 if laplacian else torch.sqrt(d[0] ** 2 + d[1] ** 2) * 2.5066
    return size.clamp(0, 1).sqrt()
