"""Hue / saturation: turns colours around the wheel and makes them more or less vivid."""

from __future__ import annotations

import torch

from ...composite.adjust import hue_saturation
from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="hue_saturation",
    label="Hue / saturation",
    group="Colour",
    help="Turns every colour around the wheel and makes colours more vivid or greyer.",
    params=(
        Param("hue", "amount", "Hue", "Turns every colour around the wheel, in degrees: 120 makes red green.", 0.0, -180.0, 180.0, icon="angle"),
        Param("saturation", "amount", "Saturation", "Grey at −1, unchanged at 0, twice as vivid at 1.", 0.0, -1.0, 1.0),
    ),
    training="exact",
    local=True,
    picture="split",
    preview={"hue": 120.0, "saturation": 0.5},
)

REACH = 0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    a = rgba[..., 3:]
    c = hue_saturation(rgba[..., :3] / a.clamp_min(1e-6), float(p["hue"]), float(p["saturation"]))
    return torch.cat([c * a, a], dim=-1)
