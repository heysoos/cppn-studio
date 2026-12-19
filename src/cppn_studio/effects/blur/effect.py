"""Gaussian blur: separable, edges clamped, sigma = radius in pixels."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="blur",
    label="Blur",
    group="Blur",
    help="Softens the picture by averaging each pixel with its neighbours.",
    params=(
        Param(
            "radius",
            "amount",
            "Radius",
            "How far the blur spreads.",
            0.01,
            0.0,
            0.1,
            unit="size",
        ),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"radius": 0.04},
)

REACH = {"param": "radius", "factor": 3}


TAPS = 16  # taps a side at most: past that they spread out (and the GPU reads between pixels)


def kernel(sigma: float, n: int) -> torch.Tensor:
    """The 1-D kernel over offsets -n..n. Up to TAPS a side it is one gaussian tap per pixel; past
    that, 2 * TAPS + 1 taps at a stride of n / TAPS, each split between the two pixels around it by
    linear interpolation: exactly what effect.glsl reads with its bilinear lookups."""
    if n <= TAPS:
        t = torch.arange(-n, n + 1, dtype=torch.float64)
        k = torch.exp(-(t * t) / (2 * sigma * sigma))
    else:
        t = torch.arange(-TAPS, TAPS + 1, dtype=torch.float64) * (n / TAPS)
        w = torch.exp(-(t * t) / (2 * sigma * sigma))
        f = torch.floor(t)
        a = t - f
        lo = (f + n).long()
        k = torch.zeros(2 * n + 2, dtype=torch.float64)  # one spare slot for the last tap's (zero) upper share
        k.index_add_(0, lo, w * (1 - a))
        k.index_add_(0, lo + 1, w * a)
        k = k[: 2 * n + 1]
    return (k / k.sum()).float()


def gaussian(rgba: torch.Tensor, sigma: float) -> torch.Tensor:
    """The gaussian blur of (H, W, 4) pixels, sigma in pixels, edges clamped. Shared with Sharpen."""
    if sigma < 1e-4:
        return rgba
    n = max(1, math.ceil(3 * sigma))
    k = kernel(sigma, n).to(dtype=rgba.dtype, device=rgba.device)
    x = rgba.permute(2, 0, 1).unsqueeze(0)  # 1, 4, H, W
    h, w = x.shape[-2:]
    # Replicate padding can't exceed the size - 1 in one call, so pad in steps.
    def pad(t, left, right, top, bottom):
        return F.pad(t, (left, right, top, bottom), mode="replicate")

    x = pad(x, n, n, 0, 0) if n < w else torch.cat(
        [x[..., :1].expand(-1, -1, -1, n), x, x[..., -1:].expand(-1, -1, -1, n)], dim=-1
    )
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(4, 1, 1, 1), groups=4)
    x = pad(x, 0, 0, n, n) if n < h else torch.cat(
        [x[..., :1, :].expand(-1, -1, n, -1), x, x[..., -1:, :].expand(-1, -1, n, -1)], dim=-2
    )
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(4, 1, 1, 1), groups=4)
    return x.squeeze(0).permute(1, 2, 0).contiguous()


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    return gaussian(rgba, float(p["radius"]))
