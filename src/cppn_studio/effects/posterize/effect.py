"""Posterize: keeps a few levels per colour channel, for flat bands of colour."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="posterize",
    label="Posterize",
    group="Colour",
    help="Keeps only a few levels of each colour channel, so smooth shading turns into flat bands.",
    params=(
        Param("levels", "amount", "Levels", "How many levels each channel keeps. Two leaves only full or none.", 4.0, 2.0, 16.0, step=1.0),
    ),
    training="soft",
    local=True,
    picture="curve",
    preview={"levels": 3.0},
    training_note="Trains through a sum of smoothsteps, one per band edge, in place of the hard staircase.",
)

REACH = 0

TIE = 1e-3  # band edges sit a hair above the half-way point, so a value exactly half-way reads the same on every machine
SOFT_WIDTH = 0.25  # half-width of each band edge while training, in levels


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    n = int(round(float(p["levels"])))
    w = SOFT_WIDTH if soft else 0.0
    a = rgba[..., 3:]
    x = rgba[..., :3] / a.clamp_min(1e-6) * (n - 1)
    out = torch.zeros_like(x)
    for k in range(1, n):
        edge = k - 0.5 + TIE
        if w > 0:
            t = ((x - (edge - w)) / (2 * w)).clamp(0, 1)
            out = out + t * t * (3 - 2 * t)
        else:
            out = out + (x >= edge).to(x.dtype)
    return torch.cat([out / (n - 1) * a, a], dim=-1)
