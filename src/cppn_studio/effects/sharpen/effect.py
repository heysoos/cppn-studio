"""Sharpen (unsharp mask): adds back the difference between the picture and its blur."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param
from ..blur.effect import gaussian

SPEC = EffectSpec(
    kind="sharpen",
    label="Sharpen",
    group="Blur",
    help="Makes fine detail and edges crisper by boosting what a blur would remove.",
    params=(
        Param("amount", "amount", "Amount", "How strongly detail is boosted.", 1.0, 0.0, 3.0),
        Param(
            "radius",
            "amount",
            "Radius",
            "How wide the detail is that gets boosted.",
            0.004,
            0.0,
            0.05,
            unit="size",
        ),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"amount": 3.0, "radius": 0.02},
)

REACH = {"param": "radius", "factor": 3}


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    blurred = gaussian(rgba, float(p["radius"]))
    out = (rgba + float(p["amount"]) * (rgba - blurred)).clamp(0, 1)
    return torch.cat([torch.minimum(out[..., :3], out[..., 3:]), out[..., 3:]], dim=-1)
