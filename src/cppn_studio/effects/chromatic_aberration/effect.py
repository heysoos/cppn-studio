"""Chromatic aberration: red and blue read from either side of each pixel, as a cheap lens fringes colour."""

from __future__ import annotations

import math

import torch

from ..base import EffectSpec, Param, pixel_centres, sample_at

SPEC = EffectSpec(
    kind="chromatic_aberration",
    label="Chromatic aberration",
    group="Stylise",
    help="Pushes the red and blue channels apart along a direction, leaving colour fringes at every edge.",
    params=(
        Param("shift", "amount", "Shift", "How far red and blue drift from green.", 0.006, 0.0, 0.05, unit="size", icon="shift"),
        Param(
            "angle",
            "amount",
            "Angle",
            "The direction they drift apart in.",
            0.0,
            0.0,
            2 * math.pi,
            unit="angle",
        ),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"shift": 0.03},
)

REACH = {"param": "shift", "factor": 1}


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    xs, ys = pixel_centres(rgba)
    s = float(p["shift"])
    dx, dy = math.cos(float(p["angle"])) * s, math.sin(float(p["angle"])) * s
    red = sample_at(rgba, xs - dx, ys - dy)
    green = sample_at(rgba, xs, ys)
    blue = sample_at(rgba, xs + dx, ys + dy)
    alpha = torch.maximum(torch.maximum(red[..., 3], green[..., 3]), blue[..., 3])  # keeps every channel under it
    return torch.stack([red[..., 0], green[..., 1], blue[..., 2], alpha], dim=-1)
