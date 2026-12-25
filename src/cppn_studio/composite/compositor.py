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

A group of layers (GroupLayer) on Pass through draws its members over the backdrop as if they lay in
its place; with an opacity or a mask the backdrop then goes part of the way to that, premultiplied:

    before + (after - before) * opacity * mask

Any other group (document/groups.py, isolated) has its members composited on nothing, and that picture
is drawn as one layer: its effects, mask, opacity and blend mode. A clip stays inside its group.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator

import math

import torch

from ..color import parse_hex
from ..document.groups import Order, any_groups, blend_of, clip_units, in_target, isolated, position
from ..document.model import Canvas, CPPNLayer, Document, GroupLayer, Layer
from ..effects.base import Space, short_side, space_on
from ..effects.registry import active_effects, apply_stack, stack_reach
from ..net.coords import Region, read_region
from ..render.layer import RenderContext, render_layer, render_mask
from .blend import BLEND_FUNCS

__all__ = ["composite_region", "flatten", "groups", "layer_rgba", "padded", "parse_hex"]


def groups(layers: list[Layer]) -> Iterator[tuple[Layer, list[Layer]]]:
    """The clipping groups of a document: each base with the layers above it that are clipped to it, bottom
    first. A clip stays inside its group of layers, so each of those has clipping groups of its own."""
    return Order(layers).units() if any_groups(layers) else clip_units(layers)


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

    The pixel size stays the region's (per axis), and a side stops at the canvas edge, or at that of what was cropped off
    it (a side already at or past the edge grows by nothing). An infinite reach grows each side out to that edge.
    """
    dx = (region.x1 - region.x0) / region.width
    dy = (region.y1 - region.y0) / region.height
    c = read_region(canvas)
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
    content: Callable[[Region], torch.Tensor] | None = None,
    part: bool = False,
) -> torch.Tensor:
    """(H, W, 4) straight-alpha content after its effects, on `region`, before mask and opacity.
    `content` draws the pixels the effects act on, in place of render_layer; `part`: not all of them."""
    # Pixel sizes are in canvas units, so a scaled layer reaches `scale` times as far.
    reach = stack_reach(fx) * layer.transform.scale * layer.effect_scale
    big, crop = padded(region, reach, canvas)
    cache = None
    if ctx.effect_cache is not None:
        # Export: once a tile's padding takes in half the canvas or more (a Twirl, a Mirror, a big
        # blur), every such tile shares one whole-canvas result instead of each rendering its own.
        whole, whole_crop = padded(region, math.inf, canvas)
        if 2 * big.width * big.height >= whole.width * whole.height:
            big, crop, cache = whole, whole_crop, ctx.effect_cache
    key = (layer.id, part, big.width, big.height, *(round(v, 9) for v in (big.x0, big.y0, big.x1, big.y1)))
    if cache is not None and key in cache:
        return _crop(cache[key], crop).to(ctx.device)
    rgba = render_layer(layer, canvas, big, ctx, should_cancel) if content is None else content(big)
    try:
        out = effected(rgba, layer, fx, space_on(big, layer, canvas))
    except torch.OutOfMemoryError:
        if cache is None:
            raise
        # The one whole-canvas pass may not fit on the device at very large sizes: run it on the CPU.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out = effected(rgba.cpu(), layer, fx, space_on(big, layer, canvas))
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
    content: Callable[[Region], torch.Tensor] | None = None,
    part: bool = False,
) -> torch.Tensor:
    """(H, W, 4) straight alpha: colour after effects; alpha = layer alpha * mask (* opacity when bake_opacity).

    Effects run on a region padded by their reach so tiles and viewports show no seams; the mask and
    opacity come after them. `content` and `part`: as for _with_effects.
    """
    fx = active_effects(layer)
    if fx:
        after = _with_effects(layer, fx, canvas, region, ctx, should_cancel, content, part)
        rgb, alpha = after[..., :3], after[..., 3]
    else:
        rgba = render_layer(layer, canvas, region, ctx, should_cancel) if content is None else content(region)
        rgb, alpha = rgba[..., :3], rgba[..., 3]
    mask = render_mask(layer, canvas, region, ctx)
    if mask is not None:
        alpha = alpha * mask
    if bake_opacity and layer.opacity != 1.0:
        alpha = alpha * layer.opacity
    return torch.cat([rgb, alpha.unsqueeze(-1)], dim=-1)


class _Stack:
    """The layers of a document as one pass draws them: those of the picture, or those of the target."""

    def __init__(self, layers: list[Layer], canvas: Canvas, ctx: RenderContext, should_cancel=None, target: bool = False, only=None, within: str = "", bare=()):
        self.layers, self.canvas, self.ctx, self.should_cancel = layers, canvas, ctx, should_cancel
        self.target, self.bare = target, bare
        self.order = Order(layers)
        self.drawn: set[str] = set()  # what this pass draws, and the groups that hold any of it
        self.aimed: dict[str, bool] = {}  # layer id -> whether it is part of the target
        self._whole: dict[bool, _Stack] = {}
        self._mark(within, bool(within) and in_target(self.order, self.order.by_id[within]), only)

    def _mark(self, group: str, aimed: bool, only) -> bool:
        """Note what is drawn in a group. All a marked group holds is part of the target, and what is
        clipped to a layer belongs where that layer does."""
        found = False
        for base, clipped in clip_units(self.order.kids[group]):
            unit = aimed or base.target
            for l in (base, *clipped):
                self.aimed[l.id] = unit
                wanted = only is None or l.id in only
                if self._mark(l.id, unit, None if wanted else only) if isinstance(l, GroupLayer) else (wanted and unit == self.target):
                    self.drawn.add(l.id)
                    found = True
        return found

    def _units(self, group: str) -> Iterator[tuple[Layer, list[Layer]]]:
        """The clipping groups that show, bottom first. A group that only holds its layers together is
        nothing but those layers: they are drawn exactly as if it were not there."""
        for base, clipped in clip_units(self.order.kids[group]):
            if not base.visible or base.opacity <= 0.0:
                continue
            if isinstance(base, GroupLayer) and (base.id in self.bare or (base.opacity >= 1.0 and base.mask is None and not isolated(base, clipped))):
                yield from self._units(base.id)
            else:
                yield base, [l for l in clipped if l.id not in self.bare]
            for l in clipped:
                if l.id in self.bare:
                    yield from self._units(l.id)

    def _is_whole(self, layer: Layer) -> bool:
        """Whether this pass draws all of the layer's own picture (a group's, all it holds)."""
        if not isinstance(layer, GroupLayer):
            return True
        inside, own = {l.id for l in self.order.flat(layer.id)}, self._own(layer)
        return self.drawn & inside == own.drawn & inside

    def _own(self, layer: Layer) -> _Stack:
        """The pass that draws all of a layer's own picture."""
        aimed = self.aimed[layer.id]
        if aimed not in self._whole:
            self._whole[aimed] = _Stack(self.layers, self.canvas, self.ctx, self.should_cancel, target=aimed)
        return self._whole[aimed]

    def _rgba(self, layer: Layer, region: Region) -> torch.Tensor:
        if not isinstance(layer, GroupLayer):
            return layer_rgba(layer, self.canvas, region, self.ctx, should_cancel=self.should_cancel)
        content = lambda r: self.inside(layer.id, r)  # noqa: E731
        return layer_rgba(layer, self.canvas, region, self.ctx, should_cancel=self.should_cancel, content=content, part=not self._is_whole(layer))

    def inside(self, group: str, region: Region) -> torch.Tensor:
        """(H, W, 4) straight alpha: what a group holds ("": the document), composited on nothing."""
        cb = torch.zeros(region.height, region.width, 3, dtype=torch.float32, device=self.ctx.device)
        ab = torch.zeros(region.height, region.width, 1, dtype=torch.float32, device=self.ctx.device)
        return torch.cat(self._paint(group, region, cb, ab), dim=-1)

    def _paint(self, group: str, region: Region, cb: torch.Tensor, ab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What a group holds, drawn over the backdrop."""
        shown = [(base, [l for l in clipped if l.id in self.drawn]) for base, clipped in self._units(group)]
        shown = [(base, clipped) for base, clipped in shown if clipped or base.id in self.drawn]
        # what lies under a layer that hides it is not worked out at all
        first = max((i for i, (base, _) in enumerate(shown) if base.id in self.drawn and hides_below(base)), default=0)
        for base, clipped in shown[first:]:
            if isinstance(base, GroupLayer) and not isolated(base, self._clipped_to(base)):
                cb, ab = self._mixed(base, region, cb, ab)
                continue
            draws = base.id in self.drawn
            own = clipped and not self._is_whole(base)  # cut to the shape of all it holds, whatever is drawn of it
            if draws or not own:
                src = self._rgba(base, region)
                shape = src[..., 3:4]
            if own:
                shape = self._own(base)._rgba(base, region)[..., 3:4]
            if draws:
                cb, ab = _over(cb, ab, src, blend_of(base))
            for layer in clipped:
                if not layer.visible or layer.opacity <= 0.0:
                    continue
                src = self._rgba(layer, region)
                cb, ab = _over(cb, ab, torch.cat([src[..., :3], src[..., 3:4] * shape], dim=-1), blend_of(layer))
        return cb, ab

    def _clipped_to(self, group: GroupLayer) -> list[Layer]:
        """What is clipped to a group, drawn in this pass or not."""
        siblings = self.order.kids[group.group]
        after = siblings[position(siblings, group) + 1 :]
        return after[:1] if after and after[0].clip else []

    def _mixed(self, group: GroupLayer, region: Region, cb: torch.Tensor, ab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A Pass through group with an opacity or a mask: before + (after - before) * opacity * mask, premultiplied."""
        after, after_a = self._paint(group.id, region, cb, ab)
        mask = render_mask(group, self.canvas, region, self.ctx)
        amount = torch.full_like(ab, group.opacity) if mask is None else mask.unsqueeze(-1) * group.opacity
        ao = torch.lerp(ab, after_a, amount)
        co = torch.lerp(cb * ab, after * after_a, amount) / ao.clamp_min(1e-8)
        return torch.where(ao > 0, co, torch.zeros_like(co)), ao


def group_pixels(group: GroupLayer, layers: list[Layer], canvas: Canvas, region: Region, ctx: RenderContext, should_cancel=None) -> torch.Tensor:
    """(H, W, 4) straight alpha: what a group holds, before its effects, mask and opacity. Layers of the
    target are left out, unless the group is part of the target itself. `layers`: the document's."""
    order = Order(layers)
    if group.id not in order.kids:
        return torch.zeros(region.height, region.width, 4, dtype=torch.float32, device=ctx.device)
    return _Stack(layers, canvas, ctx, should_cancel, target=in_target(order, order.by_id[group.id]), within=group.id).inside(group.id, region)


def composite_region(
    doc: Document,
    region: Region,
    ctx: RenderContext,
    should_cancel: Callable[[], bool] | None = None,
    target: bool = False,
    only: set[str] | None = None,
    within: str = "",
    bare: Collection[str] = (),
) -> torch.Tensor:
    """(H, W, 4) straight-alpha composite of the visible layers; transparent where nothing shows.

    The picture is made of the layers not marked as target; `target=True` composites the marked
    ones instead: the image a layer can be trained toward. `only` keeps to the layers with these ids
    (for a group, all it holds), still cut to the shape of what they are clipped to and with the look of
    the groups they are in. `within` composites what one group holds, by itself, without that group's own
    look, and `bare` leaves out the look of these groups.
    """
    return _Stack(doc.layers, doc.canvas, ctx, should_cancel, target, only, within, bare).inside(within, region)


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
