"""Ripple: the picture pushed back and forth by waves, or by rings spreading from a point."""

from __future__ import annotations

import math

import torch

from ..base import EffectSpec, Param, pixel_centres, sample_at

SPEC = EffectSpec(
    kind="ripple",
    label="Ripple",
    group="Distort",
    help="Pushes the picture back and forth in waves, or in rings spreading out from a point.",
    params=(
        Param("shape", "choice", "Shape", "Waves cross the picture in two directions; rings spread out from the centre.", "Waves", choices=("Waves", "Rings")),
        Param("centre", "point", "Centre", "Where the waves start from, and the middle of the rings.", (0.0, 0.0), unit="point"),
        Param(
            "amount",
            "amount",
            "Amount",
            "How far pixels are pushed. 0 leaves the picture as it is.",
            0.01,
            0.0,
            0.1,
            unit="size",
            icon="shift",
        ),
        Param(
            "wavelength",
            "amount",
            "Wavelength",
            "How far apart the waves are.",
            0.1,
            0.01,
            1.0,
            unit="size",
            icon="wave",
        ),
        Param("angle", "amount", "Angle", "Which way the waves run. Rings ignore it.", 0.0, 0.0, 6.2832, unit="angle"),
    ),
    training="exact",
    local=False,
    picture="handle",
    preview={"amount": 0.03, "wavelength": 0.2},
)

# waves push along both of their axes at once, so a pixel moves up to amount * sqrt(2)
REACH = {"param": "amount", "factor": 1.5}


def warp(xs: torch.Tensor, ys: torch.Tensor, p: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Where each output position (col, row) reads the picture from."""
    cx, cy = p["centre"]
    amount = float(p["amount"])
    k = 2 * math.pi / max(float(p["wavelength"]), 1e-6)
    dx, dy = xs - cx, ys - cy
    if int(p["shape"]) == 1:  # rings: pushed along the radius
        r = torch.sqrt(dx * dx + dy * dy + 1e-20)
        d = amount * torch.sin(k * r) / r
        return xs + dx * d, ys + dy * d
    c, s = math.cos(float(p["angle"])), math.sin(float(p["angle"]))
    u, v = dx * c + dy * s, -dx * s + dy * c
    du, dv = amount * torch.sin(k * v), amount * torch.sin(k * u)
    return xs + du * c - dv * s, ys + du * s + dv * c


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    return sample_at(rgba, *warp(*pixel_centres(rgba), p))
