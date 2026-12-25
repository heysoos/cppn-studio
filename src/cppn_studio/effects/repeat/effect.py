"""Repeat: one tile of the picture repeated over the whole layer, in one direction or both, every other one flipped if asked."""

from __future__ import annotations

import math

import torch

from ..base import EffectSpec, Param, pixel_centres, sample_at

SPEC = EffectSpec(
    kind="repeat",
    label="Repeat",
    group="Distort",
    help="Repeats the part of the picture round the centre, sideways, up and down, or both.",
    params=(
        Param("centre", "point", "Centre", "The middle of the part that is repeated.", (0.0, 0.0), unit="point"),
        Param(
            "direction",
            "choice",
            "Direction",
            "Horizontal repeats side by side, Vertical one above another; the other way the picture stays whole.",
            "Both",
            choices=("Both", "Horizontal", "Vertical"),
        ),
        Param("size", "amount", "Width", "How wide each tile is. 50% makes two across.", 0.5, 0.02, 2.0, unit="size", icon="width", when=("direction", ("Both", "Horizontal"))),
        Param(
            "height",
            "amount",
            "Height",
            "How tall each tile is. It is the same as the width until you change it.",
            0.5,
            0.02,
            2.0,
            unit="size",
            icon="height",
            like="size",
            when=("direction", ("Both", "Vertical")),
        ),
        Param("angle", "amount", "Angle", "Turns the direction the tiles run in; the picture in them stays upright.", 0.0, 0.0, 6.2832, unit="angle"),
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
    width, height = max(float(p["size"]), 1e-6), max(float(p["height"]), 1e-6)
    both, horizontal, vertical = (int(p["direction"]) == i for i in range(3))
    mirror = bool(p["mirror"])
    c, s = math.cos(float(p["angle"])), math.sin(float(p["angle"]))
    dx, dy = xs - cx, ys - cy
    u, v = dx * c + dy * s, -dx * s + dy * c
    if both or horizontal:
        u = _fold(u, width, mirror)
    if both or vertical:
        v = _fold(v, height, mirror)
    return cx + u * c - v * s, cy + u * s + v * c


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    return sample_at(rgba, *warp(*pixel_centres(rgba), p))
