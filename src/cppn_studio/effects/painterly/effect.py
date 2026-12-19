"""Painterly: Kuwahara's filter. Each pixel takes the average of the calmest of the four squares
that meet at it, so flat patches form and edges stay sharp."""

from __future__ import annotations

import math

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="painterly",
    label="Painterly",
    group="Blur",
    help="Flattens the picture into brush-like patches of colour while keeping its edges sharp.",
    params=(
        Param(
            "radius",
            "amount",
            "Radius",
            "How big the patches are.",
            0.01,
            0.002,
            0.05,
            unit="size",
        ),
    ),
    training="soft",
    local=False,
    picture="split",
    preview={"radius": 0.03},
    training_note="Trains through a blend of the four squares weighted by how calm each is, not a pick of the calmest.",
)

REACH = {"param": "radius", "factor": 1}

TAPS = 6  # taps a side of each square at most: past that they spread out to whole-pixel strides
SHARP = 1e-4  # how close two squares' variances must be before the canvas blends them
SOFT = 2e-3  # the same in training: wider, so the choice has a gradient
LUMA = (0.299, 0.587, 0.114)


def taps(radius_px: float) -> tuple[int, int]:
    """(stride, count): each square reads `count` whole pixels a side, `stride` apart, reaching at most
    the radius (rounded, at least 1)."""
    n = max(1, math.floor(radius_px + 0.5))
    stride = -(-n // (TAPS - 1))
    return stride, n // stride + 1


def _shifted(x: torch.Tensor, dim: int, by: int) -> torch.Tensor:
    """x read `by` whole pixels along `dim`, edges clamped."""
    size = x.shape[dim]
    idx = (torch.arange(size, device=x.device) + by).clamp(0, size - 1)
    return x.index_select(dim, idx)


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    stride, count = taps(float(p["radius"]))
    luma = rgba[..., :3] @ torch.tensor(LUMA, dtype=rgba.dtype, device=rgba.device)
    f = torch.cat([rgba, luma.unsqueeze(-1), (luma * luma).unsqueeze(-1)], dim=-1)  # rgba, l, l^2
    means = []
    for sy in (-1, 1):
        rows = sum(_shifted(f, 0, sy * j * stride) for j in range(count)) / count
        for sx in (-1, 1):
            means.append(sum(_shifted(rows, 1, sx * i * stride) for i in range(count)) / count)
    m = torch.stack(means)  # 4, H, W, 6: the order the shader walks the squares in
    var = (m[..., 5] - m[..., 4] ** 2).clamp(min=0)
    w = torch.softmax(-(var - var.amin(0)) / (SOFT if soft else SHARP), dim=0)
    return (w.unsqueeze(-1) * m[..., :4]).sum(0)
