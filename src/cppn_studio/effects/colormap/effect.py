"""Colormap: a tone of the picture (its brightness, one channel or its opacity) picks a colour from a named map."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param

# nine stops each, evenly spaced, from the matplotlib maps of the same names (their authors: CREDITS.md)
MAPS = {
    "viridis": "#440154 #472d7b #3b528b #2c728e #21918c #28ae80 #5ec962 #addc30 #fde725",
    "magma": "#000004 #1c1044 #4f127b #812581 #b5367a #e55064 #fb8761 #fec287 #fcfdbf",
    "inferno": "#000004 #1f0c48 #550f6d #88226a #ba3655 #e35933 #f98e09 #f9cb35 #fcffa4",
    "plasma": "#0d0887 #4c02a1 #7e03a8 #a92395 #cc4778 #e56b5d #f89540 #fdc527 #f0f921",
    "cividis": "#00224e #123570 #3b496c #575d6d #707173 #8a8678 #a59c74 #c3b369 #fee838",
    "turbo": "#30123b #4662d7 #36aaf9 #1ae4b6 #72fe5e #c7ef34 #fbb938 #f56918 #7a0403",
}
STOPS = 9

SPEC = EffectSpec(
    kind="colormap",
    label="Colormap",
    group="Colour",
    help="Recolours the picture with a named colour map: dark to light becomes the map's first colour to its last.",
    params=(
        Param("map", "choice", "Map", "Which colour map: viridis, magma, inferno, plasma and cividis rise evenly in lightness; turbo is a rainbow.", "viridis", choices=tuple(MAPS)),
        Param("of", "choice", "Of", "What picks the colour: brightness, one of red, green or blue, or opacity.", "brightness", choices=("brightness", "red", "green", "blue", "opacity")),
        Param("reverse", "flag", "Reverse", "Runs the map from its last colour to its first.", False),
        Param("amount", "amount", "Amount", "How much of the map replaces the original colours. Zero leaves it unchanged.", 1.0, 0.0, 1.0),
    ),
    training="exact",
    local=True,
    picture="split",
)

REACH = 0

_LUMA = (0.299, 0.587, 0.114)


def _table(name: str) -> torch.Tensor:
    return torch.tensor([[int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)] for h in MAPS[name].split()])


_TABLES = {k: _table(k) for k in MAPS}


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    a = rgba[..., 3:]
    c = rgba[..., :3] / a.clamp_min(1e-6)
    of = int(p["of"])
    if of == 0:
        t = (c * torch.tensor(_LUMA, dtype=c.dtype, device=c.device)).sum(-1, keepdim=True)
    elif of <= 3:
        t = c[..., of - 1 : of]
    else:
        t = a
    t = t.clamp(0, 1)
    if p["reverse"]:
        t = 1 - t
    table = _TABLES[list(MAPS)[int(p["map"])]].to(dtype=c.dtype, device=c.device)
    x = t * (STOPS - 1)
    i = x.detach().floor().clamp(0, STOPS - 2).long().squeeze(-1)
    f = x - i.unsqueeze(-1).to(x.dtype)
    mapped = table[i] + (table[i + 1] - table[i]) * f
    k = float(p["amount"])
    return torch.cat([(c + (mapped - c) * k) * a, a], dim=-1)
