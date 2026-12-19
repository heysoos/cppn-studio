"""Twirl: the picture turned about a point, most at the centre and not at all at the radius."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param, pixel_centres, sample_at

SPEC = EffectSpec(
    kind="twirl",
    label="Twirl",
    group="Distort",
    help="Twists the picture around a point, most at the centre and fading out toward the radius.",
    params=(
        Param("centre", "point", "Centre", "The point the picture is twisted around.", (0.0, 0.0), unit="point"),
        Param(
            "angle",
            "amount",
            "Angle",
            "How far the picture turns at the centre. Negative turns the other way.",
            3.1416,
            -12.566,
            12.566,
            unit="turn",
        ),
        Param(
            "radius",
            "amount",
            "Radius",
            "How far the twist reaches from the centre.",
            0.5,
            0.05,
            2.0,
            unit="size",
        ),
    ),
    training="exact",
    local=False,
    picture="handle",
)

REACH = {"param": "radius", "factor": 2}


def warp(xs: torch.Tensor, ys: torch.Tensor, p: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Where each output position (col, row) reads the picture from."""
    cx, cy = p["centre"]
    radius = float(p["radius"])
    dx, dy = xs - cx, ys - cy
    r = torch.sqrt(dx * dx + dy * dy + 1e-20)
    t = float(p["angle"]) * (1 - (r / radius).clamp(max=1)) ** 2  # 0 at and beyond the radius
    c, s = torch.cos(t), torch.sin(t)
    return cx + dx * c + dy * s, cy - dx * s + dy * c


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    return sample_at(rgba, *warp(*pixel_centres(rgba), p))
