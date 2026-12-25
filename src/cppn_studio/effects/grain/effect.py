"""Grain: fine film noise. Each grain's value comes from its place on the document, so it is the same every time and holds still."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param, pixel_centres

SPEC = EffectSpec(
    kind="grain",
    label="Grain",
    group="Stylise",
    help="Adds fine film grain. It is the same every time and stays put when you pan or zoom.",
    params=(
        Param("amount", "amount", "Amount", "How strong the grain is. Zero changes nothing.", 0.25, 0.0, 1.0),
        Param("size", "amount", "Size", "How big each grain is.", 0.002, 0.0005, 0.02, unit="size"),
        Param("coloured", "flag", "Coloured", "Gives each colour channel its own grain, instead of one grey grain for all.", False),
    ),
    training="exact",
    local=True,
    picture="split",
    preview={"amount": 0.6, "size": 0.008},
)

REACH = 0

_M = 0xFFFFFFFF


def hash_unit(ix: torch.Tensor, iy: torch.Tensor, salt: int) -> torch.Tensor:
    """A number in [0, 1) for each integer cell (ix, iy): a 32-bit integer hash (Chris Wellons' lowbias32), exactly what effect.glsl computes."""
    x = ((ix * 73856093) ^ (iy * 19349663) ^ salt) & _M
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M
    x = x ^ (x >> 16)
    return (x >> 8).to(torch.float32) / 16777216.0


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    cell = max(float(p["size"]), 1.0)
    ox, oy = p["doc_origin"]
    xs, ys = pixel_centres(rgba)
    ix = torch.floor((xs - ox) / cell).long()
    iy = torch.floor((ys - oy) / cell).long()
    if bool(p["coloured"]):
        n = torch.stack([hash_unit(ix, iy, s) for s in (0, 1013904223, 1664525)], dim=-1)
    else:
        n = hash_unit(ix, iy, 0).unsqueeze(-1)
    n = ((n - 0.5) * float(p["amount"])).to(rgba.dtype)
    a = rgba[..., 3:]
    c = (rgba[..., :3] / a.clamp_min(1e-6) + n).clamp(0, 1)
    return torch.cat([c * a, a], dim=-1)
