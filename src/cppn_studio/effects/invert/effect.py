"""Invert: turns the colours over, light to dark; the layer's old Invert colour setting."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="invert",
    label="Invert",
    group="Colour",
    help="Turns the colours over: light becomes dark and each colour its opposite.",
    params=(Param("amount", "amount", "Amount", "How far to turn them over: 1 is a full invert, 0.5 flat grey.", 1.0, 0.0, 1.0),),
    training="exact",
    local=True,
    picture="split",
)

REACH = 0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    a = rgba[..., 3:]
    c = rgba[..., :3] / a.clamp_min(1e-6)
    c = (c + float(p["amount"]) * (1.0 - 2.0 * c)).clamp(0.0, 1.0)
    return torch.cat([c * a, a], dim=-1)
