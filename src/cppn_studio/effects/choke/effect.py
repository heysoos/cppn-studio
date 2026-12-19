"""Choke / spread: moves the edge of the shape (its transparency) inwards or outwards."""

from __future__ import annotations

import math

import torch

from ..base import EffectSpec, Param
from ..blur.effect import gaussian

SPEC = EffectSpec(
    kind="choke",
    label="Choke / spread",
    group="Alpha",
    help="Shrinks (negative) or grows (positive) the shape's edge, keeping it crisp. Smooth rounds corners.",
    params=(
        Param(
            "amount",
            "amount",
            "Amount",
            "How far the edge moves. Negative chokes, positive spreads.",
            -0.005,
            -0.05,
            0.05,
            unit="size",
        ),
        Param(
            "smooth",
            "amount",
            "Smooth",
            "How much the edge is rounded.",
            0.004,
            0.001,
            0.05,
            unit="size",
        ),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"amount": -0.03, "smooth": 0.01},
)

REACH = {"param": "smooth", "factor": 3, "plus": "amount"}

MIN_SIGMA = 1e-4  # pixels: a smaller blur is no blur, and the level would divide by it
MIN_WINDOW = 1e-6  # the smoothstep never has zero width
BAND = 0.1  # half-width of the smoothstep that sharpens the blurred edge again


def sigma_for(amount_px: float, smooth_px: float) -> float:
    """The blur used: at least a third of the move, so the level stays clear of 0 and 1 (3 sigma
    still fits in the reach: 3 * smooth + |amount|)."""
    return max(smooth_px, abs(amount_px) / 3.0, MIN_SIGMA)


def level_for(amount_px: float, sigma: float) -> float:
    """The blurred alpha at which the edge sits so that a straight edge moves outwards by amount_px:
    the standard normal CDF at -amount / sigma."""
    return 0.5 * (1.0 + math.erf(-amount_px / sigma / math.sqrt(2.0)))


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    amount = float(p["amount"])
    sigma = sigma_for(amount, float(p["smooth"]))
    b = gaussian(rgba, sigma)
    level = level_for(amount, sigma)
    w = max(min(BAND, level, 1.0 - level), MIN_WINDOW)  # the window stays inside 0..1
    a = b[..., 3:]
    t = ((a - (level - w)) / (2 * w)).clamp(0, 1)
    a2 = t * t * (3 - 2 * t)
    rgb = b[..., :3] / a.clamp_min(1e-4) * a2
    return torch.cat([torch.minimum(rgb, a2), a2], dim=-1)
