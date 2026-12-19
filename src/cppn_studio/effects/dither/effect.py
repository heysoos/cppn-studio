"""Dither: a few levels per channel, mixed with an ordered (Bayer) dot pattern laid on the document."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param, pixel_centres

SPEC = EffectSpec(
    kind="dither",
    label="Dither",
    group="Colour",
    help="Reduces each channel to a few levels, mixing neighbours in an ordered dot pattern to fake the shades between.",
    params=(
        Param("levels", "amount", "Levels", "How many levels each channel keeps. Two leaves only full or none.", 2.0, 2.0, 8.0, step=1.0),
        Param("size", "amount", "Dot size", "How big each dot of the pattern is.", 0.004, 0.001, 0.05, unit="size", icon="grid"),
    ),
    training="skip",
    local=True,
    picture="split",
    preview={"size": 0.015},
    training_note="Left out of training: the pattern's hard steps have no gradient, so training sees the picture before it.",
)

REACH = 0


def bayer4(ix: torch.Tensor, iy: torch.Tensor) -> torch.Tensor:
    """The 4 x 4 Bayer matrix entry (0 to 15) for integer cell indices, any sign."""
    x, y = ix & 3, iy & 3
    b2 = lambda u, v: (2 * u + 3 * v) & 3  # the 2 x 2 matrix [[0, 2], [3, 1]]
    return 4 * b2(x & 1, y & 1) + b2(x >> 1, y >> 1)


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    n = float(p["levels"])
    cell = max(float(p["size"]), 1.0)
    ox, oy = p["doc_origin"]
    xs, ys = pixel_centres(rgba)
    ix = torch.floor((xs - ox) / cell).long()
    iy = torch.floor((ys - oy) / cell).long()
    t = ((bayer4(ix, iy).to(rgba.dtype) + 0.5) / 16.0).unsqueeze(-1)
    a = rgba[..., 3:]
    x = rgba[..., :3] / a.clamp_min(1e-6) * (n - 1)
    base = torch.floor(x)
    out = (base + ((x - base) > t).to(x.dtype)) / (n - 1)
    return torch.cat([out.clamp(0, 1) * a, a], dim=-1)
