"""Colour balance: tints the shadows, the midtones and the highlights each their own way."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

GREY = 128 / 255  # "#808080": no tint

SPEC = EffectSpec(
    kind="colour_balance",
    label="Colour balance",
    group="Colour",
    help="Tints the dark, middle and light parts separately: a colour away from grey pushes that part towards it.",
    params=(
        Param("shadows", "colour", "Shadows", "The tint of the dark parts. Grey leaves them as they are.", "#808080"),
        Param("midtones", "colour", "Midtones", "The tint of the middle tones. Grey leaves them as they are.", "#808080"),
        Param("highlights", "colour", "Highlights", "The tint of the light parts. Grey leaves them as they are.", "#808080"),
    ),
    training="exact",
    local=True,
    picture="split",
    preview={"shadows": "#4d73cc", "highlights": "#cc9940"},
)

REACH = 0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    a = rgba[..., 3:]
    c = rgba[..., :3] / a.clamp_min(1e-6)
    lum = (c * torch.tensor([0.299, 0.587, 0.114], dtype=c.dtype, device=c.device)).sum(-1, keepdim=True)
    ws, wh = (1 - lum) ** 2, lum**2
    wm = 1 - ws - wh
    t = lambda name: torch.tensor(p[name], dtype=c.dtype, device=c.device) - GREY  # noqa: E731
    c = (c + ws * t("shadows") + wm * t("midtones") + wh * t("highlights")).clamp(0.0, 1.0)
    return torch.cat([c * a, a], dim=-1)
