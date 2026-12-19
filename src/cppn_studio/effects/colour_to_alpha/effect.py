"""Colour to alpha: turns one colour transparent, keeping what a layer over it would need."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="colour_to_alpha",
    label="Colour to alpha",
    group="Alpha",
    help="Makes one colour transparent, like removing a background, and keeps soft edges soft.",
    params=(
        Param("colour", "colour", "Colour", "The colour to remove.", "#ffffff"),
        Param("range", "amount", "Range", "How far from the colour is still removed completely.", 0.1, 0.0, 1.0, icon="threshold"),
        Param("falloff", "amount", "Falloff", "How gradually pixels past the range come back.", 0.3, 0.0, 1.0),
    ),
    training="exact",
    local=True,
    picture="split",
    preview={"range": 0.35, "falloff": 0.4},
)

REACH = 0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    colour = torch.tensor(p["colour"], dtype=rgba.dtype, device=rgba.device)
    a = rgba[..., 3:]
    rgb = rgba[..., :3] / a.clamp_min(1e-6)
    d = (rgb - colour).abs().amax(dim=-1, keepdim=True)
    lo, width = float(p["range"]), float(p["falloff"])
    if width <= 0:  # no falloff: a hard step at the range
        t = (d >= lo).to(d.dtype)
    else:
        x = ((d - lo) / width).clamp(0, 1)
        t = x * x * (3 - 2 * x)
    out = ((rgb - colour * (1 - t)) / t.clamp_min(1e-4)).clamp(0, 1)
    return torch.cat([out * t * a, t * a], dim=-1)
