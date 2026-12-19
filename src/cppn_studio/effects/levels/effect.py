"""Levels: sets the black point, the white point and the midtones of each colour channel."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="levels",
    label="Levels",
    group="Colour",
    help="Sets the black point, the white point and the midtones, to stretch or squeeze the tones.",
    params=(
        Param("black", "amount", "Black point", "The level that becomes black. Raise it to crush the shadows.", 0.0, 0.0, 1.0),
        Param("white", "amount", "White point", "The level that becomes white. Lower it to blow out the highlights.", 1.0, 0.0, 1.0),
        Param("midtones", "amount", "Midtones", "Brightens the middle tones above 1 and darkens them below 1.", 1.0, 0.2, 4.0),
    ),
    training="exact",
    local=True,
    picture="split",
    preview={"black": 0.15, "white": 0.85, "midtones": 1.6},
)

REACH = 0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    black = float(p["black"])
    white = max(float(p["white"]), black + 0.01)
    gamma = float(p["midtones"])
    a = rgba[..., 3:]
    c = rgba[..., :3] / a.clamp_min(1e-6)
    v = ((c - black) / (white - black)).clamp(1e-6, 1.0)  # not 0: the power's slope there is unbounded
    v = v ** (1.0 / gamma)
    v = torch.where(c <= black, torch.zeros_like(v), v)
    return torch.cat([v * a, a], dim=-1)
