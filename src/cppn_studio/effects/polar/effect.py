"""Polar: a square of the picture wrapped round a point, its top edge pinched to the centre."""

from __future__ import annotations

import math

import torch

from ..base import EffectSpec, Param, pixel_centres, sample_at

SPEC = EffectSpec(
    kind="polar",
    label="Polar",
    group="Distort",
    help="Wraps the picture round a point: across becomes around, and down becomes outwards from the centre.",
    params=(
        Param("centre", "point", "Centre", "The point the picture is wrapped around.", (0.0, 0.0), unit="point"),
        Param(
            "radius",
            "amount",
            "Radius",
            "How big a circle the square round the centre fills.",
            0.5,
            0.05,
            2.0,
            unit="size",
        ),
        Param("angle", "amount", "Angle", "Turns the wrapped picture; the seam sits opposite this direction.", 0.0, 0.0, 6.2832, unit="angle"),
    ),
    training="exact",
    local=False,
    picture="handle",
)

REACH = "inf"


def warp(xs: torch.Tensor, ys: torch.Tensor, p: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Where each output position (col, row) reads the picture from: the angle round the centre
    picks across the square of side 2 * radius about it, the distance from the centre down it."""
    cx, cy = p["centre"]
    radius = float(p["radius"])
    c, s = math.cos(float(p["angle"])), math.sin(float(p["angle"]))
    dx, dy = xs - cx, ys - cy
    u, v = dx * c + dy * s, -dx * s + dy * c
    across = radius / math.pi * torch.atan2(v, u)
    down = 2 * torch.sqrt(dx * dx + dy * dy) - radius
    return cx + across * c - down * s, cy + across * s + down * c


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    return sample_at(rgba, *warp(*pixel_centres(rgba), p))
