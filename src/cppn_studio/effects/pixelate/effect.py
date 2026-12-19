"""Pixelate: big square pixels, each the picture at its cell's centre. Cells sit on the document's grid."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param, pixel_centres, sample_at

SPEC = EffectSpec(
    kind="pixelate",
    label="Pixelate",
    group="Stylise",
    help="Turns the picture into big square pixels, each one colour. The grid stays put when you pan or zoom.",
    params=(
        Param("size", "amount", "Pixel size", "How big each square is.", 0.03, 0.002, 0.3, unit="size", icon="grid"),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"size": 0.06},
)

REACH = {"param": "size", "factor": 1}


def cell_centres(rgba: torch.Tensor, p: dict) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The centre (col, row) of the document-grid cell each pixel is in, and the cell's size in pixels (at least one)."""
    cell = max(float(p["size"]), 1.0)
    ox, oy = p["doc_origin"]
    xs, ys = pixel_centres(rgba)
    cx = ox + (torch.floor((xs - ox) / cell) + 0.5) * cell
    cy = oy + (torch.floor((ys - oy) / cell) + 0.5) * cell
    return cx, cy, cell


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    cx, cy, _ = cell_centres(rgba, p)
    return sample_at(rgba, cx, cy)
