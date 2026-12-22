"""Composite the document's layers over a region, in PyTorch.

Used for export and for training through the composite. The WebGL compositor in the UI
must produce the same result. For each visible layer, bottom first, with backdrop (Cb, ab):

    Cm = (1 - ab) * Cs + ab * B(Cb, Cs)
    ao = as + ab * (1 - as)
    Co = (as * Cm + (1 - as) * ab * Cb) / ao        (Co = 0 where ao = 0)

where Cs is the layer colour after its effects (colour settings are effects too) and as = layer
alpha * mask * opacity.

Layers marked `clip` form a clipping group with the first unmarked layer below them (the base):
each is drawn like any layer, but its alpha is multiplied by the base's alpha (mask and opacity
included), so it shows only where the base does. A hidden base hides its group.
"""

from __future__ import annotations

from collections.abc import Callable

import math

import torch

from ..color import parse_hex
from ..document.model import Canvas, CPPNLayer, Document, Layer
from ..effects.base import Space, short_side
from ..effects.registry import active_effects, apply_stack, stack_reach
from ..net.coords import Region, canvas_region
from ..render.layer import RenderContext, render_layer, render_mask
from .blend import BLEND_FUNCS

__all__ = ["composite_region", "flatten", "groups", "layer_rgba", "padded", "parse_hex"]


def groups(layers: list[Layer]):
    """Each base layer with the layers above it that are clipped to it, bottom first."""
    i = 0
    while i < len(layers):
        j = i + 1
        while j < len(layers) and layers[j].clip:
            j += 1
        yield layers[i], layers[i + 1 : j]  # a clipped layer with nothing below it is its own base
        i = j


def hides_below(layer: Layer) -> bool:
    """Whether a shown layer covers everything under it: a network without an alpha output, drawn
    fully opaque in normal blend with no mask and no effect (the twin of the UI's hidesBelow)."""
    plain = layer.opacity >= 1.0 and layer.blend == "normal" and layer.mask is None and not active_effects(layer)
    return plain and isinstance(layer, CPPNLayer) and not layer.net.alpha


def _over(cb: torch.Tensor, ab: torch.Tensor, src: torch.Tensor, blend: str) -> tuple[torch.Tensor, torch.Tensor]:
    cs, a_s = src[..., :3], src[..., 3:4]
    cm = (1.0 - ab) * cs + ab * BLEND_FUNCS[blend](cb, cs)
    ao = a_s + ab * (1.0 - a_s)
    co = (a_s * cm + (1.0 - a_s) * ab * cb) / ao.clamp_min(1e-8)
    return torch.where(ao > 0, co, torch.zeros_like(co)), ao


def padded(region: Region, reach: float, canvas: Canvas) -> tuple[Region, tuple[int, int, int, int]]:
    """The region grown by `reach` (shares of the canvas's short side) on each side, and the crop back: (left, top, right, bottom) pixels.

    The pixel size stays the region's (per axis), and a side stops at the canvas edge (a side already
    at or past the edge grows by nothing). An infinite reach grows each side out to the canvas edge.
    """
    dx = (region.x1 - region.x0) / region.width
    dy = (region.y1 - region.y0) / region.height
    c = canvas_region(canvas)
    eps = 1e-6

    def room(inside: float, step: float) -> int:  # whole pixels between the region's edge and the canvas edge
        return max(0, math.floor(inside / step + eps))

    avail = (
        room(region.x0 - c.x0, dx),
        room(region.y0 - c.y0, dy),
        room(c.x1 - region.x1, dx),
        room(c.y1 - region.y1, dy),
    )
    n = None if math.isinf(reach) else math.ceil(reach * short_side(canvas) / min(dx, dy) - eps)
    left, top, right, bottom = (a if n is None else max(0, min(n, a)) for a in avail)
    big = Region(
        region.x0 - left * dx,
        region.y0 - top * dy,
        region.x1 + right * dx,
        region.y1 + bottom * dy,
        region.width + left + right,
        region.height + top + bottom,
    )
    return big, (left, top, right, bottom)


def _crop(t: torch.Tensor, crop: tuple[int, int, int, int]) -> torch.Tensor:
    left, top, right, bottom = crop
    return t[top : t.shape[0] - bottom, left : t.shape[1] - right]


TRAIN_ALPHA_FLOOR = 1e-3  # training's unpremultiply takes its gradients as if alpha were at least this


def effected(rgba: torch.Tensor, layer: Layer, fx: list, space: Space, training: bool = False, resample: Callable[[torch.Tensor], torch.Tensor] | None = None) -> torch.Tensor:
    """(H, W, 4) straight-alpha pixels after the effects `fx`.

    The one place the canvas and training share: premultiply, the stack, unpremultiply.
    With `training` the soft effects use their smooth stand-in and the "skip" ones are left out.
    `resample`, if given, moves the premultiplied pixels before the stack (training reads its warps
    with it, see trainer.shared_reads); `space` is then that of its result."""
    alpha = rgba[..., 3:4]
    pre = torch.cat([rgba[..., :3] * alpha, alpha], dim=-1)
    out = apply_stack(pre if resample is None else resample(pre), fx, space, training=training)
    a = out[..., 3:4]
    straight = out[..., :3] / a.clamp_min(1e-8)
    if training:
        # rgb / a has gradients of 1 / a and rgb / a^2, huge in the faint fringe a blur or choke
        # leaves: take them as if alpha were at least TRAIN_ALPHA_FLOOR, keeping the values exact.
        soft = out[..., :3] / a.clamp_min(TRAIN_ALPHA_FLOOR)
        straight = soft + (straight - soft).detach()
    return torch.cat([torch.where(a > 1e-8, straight, torch.zeros_like(straight)), a], dim=-1)


def _with_effects(
    layer: Layer,
    fx: list,
    canvas: Canvas,
    region: Region,
    ctx: RenderContext,
    should_cancel: Callable[[], bool] | None,
) -> torch.Tensor:
    """(H, W, 4) straight-alpha content after its effects, on `region`, before mask and opacity."""
    # Pixel sizes are in canvas units, so a scaled layer reaches `scale` times as far.
    reach = stack_reach(fx) * layer.transform.scale
    big, crop = padded(region, reach, canvas)
    cache = None
    if ctx.effect_cache is not None:
        # Export: once a tile's padding takes in half the canvas or more (a Twirl, a Mirror, a big
        # blur), every such tile shares one whole-canvas result instead of each rendering its own.
        whole, whole_crop = padded(region, math.inf, canvas)
        if 2 * big.width * big.height >= whole.width * whole.height:
            big, crop, cache = whole, whole_crop, ctx.effect_cache
    key = (layer.id, big.width, big.height, *(round(v, 9) for v in (big.x0, big.y0, big.x1, big.y1)))
    if cache is not None and key in cache:
        return _crop(cache[key], crop).to(ctx.device)
    rgba = render_layer(layer, canvas, big, ctx, should_cancel)
    try:
        out = effected(rgba, layer, fx, Space(big, layer.transform, short_side(canvas)))
    except torch.OutOfMemoryError:
        if cache is None:
            raise
        # The one whole-canvas pass may not fit on the device at very large sizes: run it on the CPU.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out = effected(rgba.cpu(), layer, fx, Space(big, layer.transform, short_side(canvas)))
    if cache is not None:
        cache[key] = out.cpu()  # a whole canvas can be large: keep it off the device, send each tile's crop back
    return _crop(out, crop).to(ctx.device)


def layer_rgba(
    layer: Layer,
    canvas: Canvas,
    region: Region,
    ctx: RenderContext,
    bake_opacity: bool = True,
    should_cancel: Callable[[], bool] | None = None,
) -> torch.Tensor:
    """(H, W, 4) straight alpha: colour after effects; alpha = layer alpha * mask (* opacity when bake_opacity).

    Effects run on a region padded by their reach so tiles and viewports show no seams; the mask and
    opacity come after them.
    """
    fx = active_effects(layer)
    if fx:
        content = _with_effects(layer, fx, canvas, region, ctx, should_cancel)
        rgb, alpha = content[..., :3], content[..., 3]
    else:
        rgba = render_layer(layer, canvas, region, ctx, should_cancel)
        rgb, alpha = rgba[..., :3], rgba[..., 3]
    mask = render_mask(layer, canvas, region, ctx)
    if mask is not None:
        alpha = alpha * mask
    if bake_opacity and layer.opacity != 1.0:
        alpha = alpha * layer.opacity
    return torch.cat([rgb, alpha.unsqueeze(-1)], dim=-1)


def composite_region(
    doc: Document,
    region: Region,
    ctx: RenderContext,
    should_cancel: Callable[[], bool] | None = None,
    target: bool = False,
    only: set[str] | None = None,
) -> torch.Tensor:
    """(H, W, 4) straight-alpha composite of the visible layers; transparent where nothing shows.

    The picture is made of the layers not marked as target; `target=True` composites the marked
    ones instead: the image a layer can be trained toward. `only` keeps to the layers with these ids,
    still cut to the shape of what they are clipped to.
    """
    drawn = lambda layer: only is None or layer.id in only  # noqa: E731
    cb = torch.zeros(region.height, region.width, 3, dtype=torch.float32, device=ctx.device)
    ab = torch.zeros(region.height, region.width, 1, dtype=torch.float32, device=ctx.device)
    shown = [(base, [l for l in clipped if drawn(l)]) for base, clipped in groups(doc.layers) if base.visible and base.opacity > 0.0 and base.target == target]
    shown = [(base, clipped) for base, clipped in shown if clipped or drawn(base)]
    # what lies under a layer that hides it is not worked out at all
    first = max((i for i, (base, _) in enumerate(shown) if drawn(base) and hides_below(base)), default=0)
    for base, clipped in shown[first:]:
        src = layer_rgba(base, doc.canvas, region, ctx, should_cancel=should_cancel)
        shape = src[..., 3:4]
        if drawn(base):
            cb, ab = _over(cb, ab, src, base.blend)
        for layer in clipped:
            if not layer.visible or layer.opacity <= 0.0:
                continue
            src = layer_rgba(layer, doc.canvas, region, ctx, should_cancel=should_cancel)
            cb, ab = _over(cb, ab, torch.cat([src[..., :3], src[..., 3:4] * shape], dim=-1), layer.blend)
    return torch.cat([cb, ab], dim=-1)


def thumbnail(doc: Document, ctx: RenderContext, long_side: int = 256):
    """(h, w, 3) uint8 numpy preview of the flattened document."""
    from ..net.coords import canvas_region

    c = doc.canvas
    scale = long_side / max(c.width_px, c.height_px)
    w, h = max(1, round(c.width_px * scale)), max(1, round(c.height_px * scale))
    rgb = flatten(composite_region(doc, canvas_region(c, w, h), ctx), c.background)
    return torch.round(rgb.clamp(0, 1) * 255).cpu().numpy().astype("uint8")


def flatten(rgba: torch.Tensor, background: str | None) -> torch.Tensor:
    """(H, W, 4) -> (H, W, 3) over the background colour; None means white."""
    bg = torch.tensor(parse_hex(background) if background else (1.0, 1.0, 1.0), dtype=rgba.dtype, device=rgba.device)
    alpha = rgba[..., 3:4]
    return rgba[..., :3] * alpha + bg * (1.0 - alpha)
