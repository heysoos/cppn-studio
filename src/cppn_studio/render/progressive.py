"""Budgeted progressive rendering: something on screen within the budget, then the full-resolution pass.

Only resolution bends to stay interactive; every pass is the same float32 evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import torch

from ..document.model import Canvas, CPPNLayer, Layer
from ..net.coords import Region
from .layer import RenderContext, render_layer

FIRST_PASS_BUDGET_S = 0.04
DOWNSCALE_FACTORS = (1, 2, 4, 8)


def plan_passes(region: Region, pixels_per_sec: float) -> list[Region]:
    """[region] if it fits the budget, else [a smaller pass of the same rectangle, region]."""
    for factor in DOWNSCALE_FACTORS:
        w, h = math.ceil(region.width / factor), math.ceil(region.height / factor)
        if w * h / pixels_per_sec <= FIRST_PASS_BUDGET_S:
            break
    if factor == 1:
        return [region]
    return [Region(region.x0, region.y0, region.x1, region.y1, w, h), region]


def render_progressive(
    layer: Layer,
    canvas: Canvas,
    region: Region,
    ctx: RenderContext,
    pixels_per_sec: float,
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[torch.Tensor]:
    """Yield one (H, W, 4) render per planned pass; image and fill layers are cheap and get one full pass."""
    passes = plan_passes(region, pixels_per_sec) if isinstance(layer, CPPNLayer) else [region]
    for pass_region in passes:
        yield render_layer(layer, canvas, pass_region, ctx, should_cancel)
