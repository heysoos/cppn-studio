"""Fill: paints every pixel one colour, keeping the shape's transparency."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="fill",
    label="Fill",
    group="Shape",
    help="Paints the whole shape one colour. Its transparency stays, so soft edges stay soft.",
    params=(
        Param("colour", "colour", "Colour", "The colour to paint.", "#40a0ff"),
        Param("amount", "amount", "Amount", "How much of the colour: 1 covers the picture, less lets it show through.", 1.0, 0.0, 1.0),
    ),
    training="exact",
    local=True,
    picture="split",
)

REACH = 0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    a = rgba[..., 3:]
    k = float(p["amount"])
    colour = torch.tensor(p["colour"], dtype=rgba.dtype, device=rgba.device)
    return torch.cat([rgba[..., :3] * (1 - k) + colour * a * k, a], dim=-1)
