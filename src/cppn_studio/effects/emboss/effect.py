"""Emboss: the picture's brightness slope along a light direction, as grey relief."""

from __future__ import annotations

import math

import torch

from ..base import EffectSpec, Param, pixel_centres, sample_at

SPEC = EffectSpec(
    kind="emboss",
    label="Emboss",
    group="Edges",
    help="Turns the picture into grey relief, lit from one side, as if pressed into metal.",
    params=(
        Param(
            "angle",
            "amount",
            "Light angle",
            "The direction the light comes from.",
            0.785,
            0.0,
            2 * math.pi,
            unit="angle",
        ),
        Param("depth", "amount", "Depth", "How steep the relief is. Zero leaves a flat grey.", 2.0, 0.0, 8.0),
        Param(
            "width",
            "amount",
            "Width",
            "How far apart the compared pixels are, so how broad the relief is.",
            0.002,
            0.0005,
            0.02,
            unit="size",
        ),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"width": 0.008},
)

REACH = {"param": "width", "factor": 1}

_LUMA = (0.299, 0.587, 0.114)


def _luma(rgba: torch.Tensor) -> torch.Tensor:
    return rgba[..., 0] * _LUMA[0] + rgba[..., 1] * _LUMA[1] + rgba[..., 2] * _LUMA[2]


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    xs, ys = pixel_centres(rgba)
    w = float(p["width"])
    dx, dy = math.cos(float(p["angle"])) * w, math.sin(float(p["angle"])) * w
    slope = _luma(sample_at(rgba, xs + dx, ys + dy)) - _luma(sample_at(rgba, xs - dx, ys - dy))
    v = (0.5 + float(p["depth"]) * slope).clamp(0, 1).unsqueeze(-1)
    a = rgba[..., 3:]
    return torch.cat([v * a, v * a, v * a, a], dim=-1)
