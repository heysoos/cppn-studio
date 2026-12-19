"""Brightness / contrast: lifts or lowers the colours, and spreads them from or pulls them to grey."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="brightness_contrast",
    label="Brightness / contrast",
    group="Colour",
    help="Makes the colours lighter or darker, and pushes them apart from grey or draws them together.",
    params=(
        Param("brightness", "amount", "Brightness", "Lighter to the right, darker to the left.", 0.0, -1.0, 1.0, icon="brightness"),
        Param("contrast", "amount", "Contrast", "More contrast to the right, flatter to the left.", 0.0, -1.0, 1.0, icon="contrast"),
    ),
    training="exact",
    local=True,
    picture="split",
    preview={"brightness": 0.25, "contrast": 0.5},
)

REACH = 0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    a = rgba[..., 3:]
    c = rgba[..., :3] / a.clamp_min(1e-6)
    k = 4.0 ** float(p["contrast"])  # a quarter to four times the spread round mid-grey
    c = ((c - 0.5) * k + 0.5 + 0.5 * float(p["brightness"])).clamp(0.0, 1.0)
    return torch.cat([c * a, a], dim=-1)
