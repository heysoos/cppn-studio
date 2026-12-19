"""Halftone: dots that grow with darkness, like print. Cells sit on the document's grid."""

from __future__ import annotations

import torch

from ..base import EffectSpec, Param, sample_at
from ..pixelate.effect import cell_centres

SPEC = EffectSpec(
    kind="halftone",
    label="Halftone",
    group="Stylise",
    help="Redraws the picture as ink dots on paper, bigger where it is darker. The grid stays put when you pan or zoom.",
    params=(
        Param("size", "amount", "Dot spacing", "The distance between dot centres.", 0.02, 0.003, 0.2, unit="size", icon="grid"),
        Param("ink", "colour", "Ink", "The colour of the dots.", "#1a1a1f"),
        Param("paper", "colour", "Paper", "The colour between the dots.", "#f2ede0"),
    ),
    training="soft",
    local=False,
    picture="split",
    preview={"size": 0.05},
    training_note="Trains through dots with a wide, smooth edge, so a slight change in darkness moves it.",
)

REACH = {"param": "size", "factor": 1}

_LUMA = (0.299, 0.587, 0.114)
FILL = 0.75  # a dot of full darkness reaches this many cells from its centre: past the corners, so it is solid


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    cx, cy, cell = cell_centres(rgba, p)
    h, w = rgba.shape[:2]
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=rgba.dtype, device=rgba.device), torch.arange(w, dtype=rgba.dtype, device=rgba.device), indexing="ij"
    )
    c = sample_at(rgba, cx, cy)
    straight = c[..., :3] / c[..., 3:].clamp_min(1e-6)
    luma = (straight[..., 0] * _LUMA[0] + straight[..., 1] * _LUMA[1] + straight[..., 2] * _LUMA[2]).clamp(0, 1)
    radius = FILL * cell * torch.sqrt((1.0 - luma).clamp_min(1e-12))
    dist = torch.sqrt((xs + 0.5 - cx) ** 2 + (ys + 0.5 - cy) ** 2 + 1e-20)
    edge = max(0.5, 0.15 * cell) if soft else 0.5  # half the dot's edge, in pixels
    t = ((dist - (radius - edge)) / (2 * edge)).clamp(0, 1)
    cover = (1.0 - t * t * (3 - 2 * t)) * (radius / edge).clamp(0, 1)
    ink = torch.tensor(p["ink"], dtype=rgba.dtype, device=rgba.device)
    paper = torch.tensor(p["paper"], dtype=rgba.dtype, device=rgba.device)
    a = rgba[..., 3:]
    colour = paper + (ink - paper) * cover.unsqueeze(-1)
    return torch.cat([colour * a, a], dim=-1)
