"""Glow: the bright parts of the picture, blurred and screened back over it."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param
from ..blur.effect import gaussian

SPEC = EffectSpec(
    kind="glow",
    label="Glow",
    group="Shape",
    help="Lets the bright parts of the picture bleed light around them, past the shape's edge too.",
    params=(
        Param("colour", "colour", "Colour", "Tints the light. White keeps the colours of the bright parts.", "#ffffff"),
        Param(
            "radius",
            "amount",
            "Radius",
            "How far the light spreads.",
            0.03,
            0.0,
            0.1,
            unit="size",
        ),
        Param("threshold", "amount", "Threshold", "How bright a part must be to glow. 0 lets everything glow, 1 nothing.", 0.5, 0.0, 1.0, icon="threshold"),
        Param("strength", "amount", "Strength", "How strong the light is. 0 turns the glow off.", 1.0, 0.0, 4.0),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"radius": 0.06, "threshold": 0.25, "strength": 2.0},
)

REACH = {"param": "radius", "factor": 3}

LUMA = (0.299, 0.587, 0.114)


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    thr = float(p["threshold"])
    luma = rgba[..., :3] @ torch.tensor(LUMA, dtype=rgba.dtype, device=rgba.device)
    bright = rgba * ((luma - thr) / max(1.0 - thr, 1e-3)).clamp(0, 1).unsqueeze(-1)
    g = gaussian(bright, float(p["radius"]))
    k = float(p["strength"])
    ga = (k * g[..., 3:]).clamp(max=1)
    colour = torch.tensor(p["colour"], dtype=rgba.dtype, device=rgba.device)
    glow = torch.cat([torch.minimum(k * colour * g[..., :3], ga), ga], dim=-1)
    return rgba + glow - rgba * glow  # screen: never past 1, and still premultiplied
