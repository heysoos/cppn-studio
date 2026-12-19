"""Stroke (kind "outline"): a line of colour round the shape's edge (its transparency), laid under the layer."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param
from ..blur.effect import gaussian
from ..choke.effect import BAND, MIN_WINDOW, level_for, sigma_for

SPEC = EffectSpec(
    kind="outline",
    label="Stroke",
    group="Shape",
    help="Draws a line of colour round the outside of the shape, following its transparent edge.",
    params=(
        Param("colour", "colour", "Colour", "The colour of the line.", "#ffbf40"),
        Param(
            "width",
            "amount",
            "Width",
            "How far the line reaches out from the edge.",
            0.006,
            0.0,
            0.05,
            unit="size",
        ),
        Param(
            "smooth",
            "amount",
            "Smooth",
            "How much the line's corners are rounded.",
            0.002,
            0.001,
            0.05,
            unit="size",
        ),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"width": 0.03, "smooth": 0.006},
)

REACH = {"param": "smooth", "factor": 3, "plus": "width"}


def ring(rgba: torch.Tensor, width_px: float, smooth_px: float) -> torch.Tensor:
    """(H, W, 1): the shape's alpha spread outwards by width_px, as Choke / spread grows it."""
    sigma = sigma_for(width_px, smooth_px)
    a = gaussian(rgba, sigma)[..., 3:]
    level = level_for(width_px, sigma)
    w = max(min(BAND, level, 1.0 - level), MIN_WINDOW)
    t = ((a - (level - w)) / (2 * w)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def under(rgba: torch.Tensor, colour, alpha: torch.Tensor) -> torch.Tensor:
    """A flat colour with this alpha, laid under the premultiplied picture."""
    c = torch.tensor(colour, dtype=rgba.dtype, device=rgba.device)
    return rgba + (1 - rgba[..., 3:]) * torch.cat([c * alpha, alpha], dim=-1)


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    return under(rgba, p["colour"], ring(rgba, float(p["width"]), float(p["smooth"])))
