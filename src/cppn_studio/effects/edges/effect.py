"""Edges: a Sobel filter over the picture's brightness and its alpha, drawn as lines."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..base import EffectSpec, Param

SPEC = EffectSpec(
    kind="edges",
    label="Edges",
    group="Edges",
    help="Finds the outlines in the picture and draws them as lines.",
    params=(
        Param(
            "width",
            "amount",
            "Width",
            "How far apart the compared pixels are, so how thick the lines are.",
            0.002,
            0.0005,
            0.02,
            unit="size",
        ),
        Param("strength", "amount", "Strength", "How easily a small change counts as an edge.", 1.0, 0.0, 4.0),
        Param("colour", "colour", "Colour", "The colour of the lines.", "#000000"),
        Param(
            "keep",
            "choice",
            "Keep",
            "Draw the lines alone, or over the picture they came from.",
            "lines over layer",
            choices=("lines", "lines over layer"),
        ),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"width": 0.012, "strength": 3.0},
)

REACH = {"param": "width", "factor": 1.5}

_LUMA = (0.299, 0.587, 0.114)


def _shifted(x: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    """(1, C, H, W) read at (col + dx, row + dy) with bilinear lookups and clamped edges."""
    h, w = x.shape[-2:]
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=x.dtype, device=x.device), torch.arange(w, dtype=x.dtype, device=x.device), indexing="ij"
    )
    gx = 2 * (xs + 0.5 + dx) / w - 1
    gy = 2 * (ys + 0.5 + dy) / h - 1
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _sobel(x: torch.Tensor, w: float) -> torch.Tensor:
    """Sobel gradient magnitude of a (1, 1, H, W) plane over samples w pixels apart (a full step reads 1)."""
    s = lambda dx, dy: _shifted(x, dx * w, dy * w)
    gx = (s(1, -1) + 2 * s(1, 0) + s(1, 1) - s(-1, -1) - 2 * s(-1, 0) - s(-1, 1)) / 4
    gy = (s(-1, 1) + 2 * s(0, 1) + s(1, 1) - s(-1, -1) - 2 * s(0, -1) - s(1, -1)) / 4
    return torch.sqrt(gx * gx + gy * gy + 1e-20)


def apply(rgba: torch.Tensor, p: dict, soft: bool = False) -> torch.Tensor:
    x = rgba.permute(2, 0, 1).unsqueeze(0)
    luma = sum(c * x[:, i : i + 1] for i, c in enumerate(_LUMA))
    w = float(p["width"])
    m = (float(p["strength"]) * torch.maximum(_sobel(luma, w), _sobel(x[:, 3:], w))).clamp(0, 1)
    m = m.squeeze(0).permute(1, 2, 0)  # H, W, 1
    colour = torch.tensor(p["colour"], dtype=rgba.dtype, device=rgba.device)
    lines = torch.cat([colour * m, m], dim=-1)
    if int(p["keep"]) == 1:
        return lines + rgba * (1 - m)
    return lines
