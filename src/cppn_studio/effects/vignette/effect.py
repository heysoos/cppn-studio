"""Vignette: darkens the picture toward the edges, around a centre."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="vignette",
    label="Vignette",
    group="Colour",
    help="Darkens the picture toward the edges, leaving the middle clear.",
    params=(
        Param("centre", "point", "Centre", "The point the light falls away from.", (0.0, 0.0), unit="point"),
        Param("amount", "amount", "Amount", "How dark the edges get. Zero changes nothing; one goes to black.", 0.7, 0.0, 1.0),
        Param(
            "radius",
            "amount",
            "Radius",
            "How far from the centre the picture is fully darkened.",
            0.6,
            0.05,
            2.0,
            unit="size",
        ),
        Param("softness", "amount", "Softness", "How wide the fall-off is. Zero is a hard ring; one starts at the centre.", 0.7, 0.0, 1.0),
    ),
    training="exact",
    local=True,
    picture="handle",
)

REACH = 0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    cx, cy = p["centre"]
    radius = float(p["radius"])
    lo = radius * (1.0 - float(p["softness"]))
    h, w = rgba.shape[:2]
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=rgba.dtype, device=rgba.device), torch.arange(w, dtype=rgba.dtype, device=rgba.device), indexing="ij"
    )
    d = torch.sqrt((xs + 0.5 - cx) ** 2 + (ys + 0.5 - cy) ** 2 + 1e-20)
    if radius - lo <= 0:
        dark = (d >= radius).to(rgba.dtype)
    else:
        t = ((d - lo) / (radius - lo)).clamp(0, 1)
        dark = t * t * (3 - 2 * t)
    v = (1.0 - float(p["amount"]) * dark).unsqueeze(-1)
    return torch.cat([rgba[..., :3] * v, rgba[..., 3:]], dim=-1)
