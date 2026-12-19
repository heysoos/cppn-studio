"""Repeat: one square of the picture tiled over the whole layer, every other tile flipped if asked."""

from __future__ import annotations

import math

import torch

from ..base import EffectSpec, Param, pixel_centres, sample_at

SPEC = EffectSpec(
    kind="repeat",
    label="Repeat",
    group="Distort",
    help="Tiles one square of the picture, the one round the centre, over the whole layer.",
    params=(
        Param("centre", "point", "Centre", "The middle of the square that is repeated.", (0.0, 0.0), unit="point"),
        Param(
            "size",
            "amount",
            "Size",
            "How wide each tile is. 50% makes two across.",
            0.5,
            0.02,
            2.0,
            unit="size",
            icon="grid",
        ),
        Param("angle", "amount", "Angle", "Turns the grid of tiles.", 0.0, 0.0, 6.2832, unit="angle"),
        Param("mirror", "flag", "Mirror", "Flips every other tile, so neighbouring tiles meet without a seam.", False),
    ),
    training="exact",
    local=False,
    picture="handle",
)

REACH = "inf"


def _fold(d: torch.Tensor, size: float, mirror: bool) -> torch.Tensor:
    """An offset from the centre brought into the middle tile, -size / 2 .. size / 2."""
    t = d / size + 0.5
    k = torch.floor(t)
    f = t - k
    if mirror:
        f = torch.where(k - 2 * torch.floor(k / 2) > 0.5, 1 - f, f)
    return size * (f - 0.5)


def warp(xs: torch.Tensor, ys: torch.Tensor, p: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Where each output position (col, row) reads the picture from."""
    cx, cy = p["centre"]
    size = max(float(p["size"]), 1e-6)
    mirror = bool(p["mirror"])
    c, s = math.cos(float(p["angle"])), math.sin(float(p["angle"]))
    dx, dy = xs - cx, ys - cy
    u = _fold(dx * c + dy * s, size, mirror)
    v = _fold(-dx * s + dy * c, size, mirror)
    return cx + u * c - v * s, cy + u * s + v * c


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    return sample_at(rgba, *warp(*pixel_centres(rgba), p))
