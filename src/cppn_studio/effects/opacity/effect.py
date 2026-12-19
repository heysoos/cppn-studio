"""Opacity: makes the layer see-through at this point in the chain."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="opacity",
    label="Opacity",
    group="Alpha",
    help="Makes the picture see-through here in the chain, so later steps see it fainter (the layer's own opacity acts last).",
    params=(Param("amount", "amount", "Amount", "How solid the picture stays: 1 leaves it, 0 makes it vanish.", 0.5, 0.0, 1.0, icon="opacity"),),
    training="exact",
    local=True,
    picture="split",
)

REACH = 0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    return rgba * float(p["amount"])
