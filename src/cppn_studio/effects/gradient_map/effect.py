"""Gradient map: each pixel's brightness picks a colour from a gradient of three stops."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="gradient_map",
    label="Gradient map",
    group="Colour",
    help="Recolours the picture: its brightness picks a colour along a gradient from shadows to highlights.",
    params=(
        Param("shadows", "colour", "Shadows", "The colour the darkest parts take.", "#140d40"),
        Param("mids", "colour", "Mids", "The colour the middle tones take.", "#d94059"),
        Param("highlights", "colour", "Highlights", "The colour the brightest parts take.", "#ffd973"),
        Param("amount", "amount", "Amount", "How much of the gradient replaces the original colours. Zero leaves it unchanged.", 1.0, 0.0, 1.0),
    ),
    training="exact",
    local=True,
    picture="split",
)

REACH = 0

_LUMA = (0.299, 0.587, 0.114)


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    a = rgba[..., 3:]
    c = rgba[..., :3] / a.clamp_min(1e-6)
    luma = (c * torch.tensor(_LUMA, dtype=c.dtype, device=c.device)).sum(-1, keepdim=True).clamp(0, 1)
    lo, mid, hi = (torch.tensor(p[k], dtype=c.dtype, device=c.device) for k in ("shadows", "mids", "highlights"))
    t_lo = (luma * 2).clamp(0, 1)
    t_hi = (luma * 2 - 1).clamp(0, 1)
    mapped = torch.where(luma < 0.5, lo + (mid - lo) * t_lo, mid + (hi - mid) * t_hi)
    k = float(p["amount"])
    return torch.cat([(c + (mapped - c) * k) * a, a], dim=-1)
