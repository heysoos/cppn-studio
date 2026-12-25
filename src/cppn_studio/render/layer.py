"""Render one layer over a region: straight-alpha RGBA, before its effects, mask and opacity."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from ..assets.sample import image_extent, sample_image
from ..assets.store import AssetStore
from ..color import parse_hex, parse_hex_alpha
from ..document.groups import mask_frame
from ..document.model import Canvas, CPPNLayer, Document, FillLayer, GroupLayer, ImageLayer, Layer, NetworkSpec, TextLayer
from ..net import expr
from ..net.coords import Region, canvas_region, pixel_size, region_grid, to_layer_space
from ..net.cppn import NetRegistry

MIN_CHUNK_PX = 4096
RGB = ("r", "g", "b")
MAX_MASK_DEPTH = 8  # masks reading masks reading masks: loops are refused, this bounds long chains
PICTURE_PX = 768  # the long side of a layer's picture when an image input reads it


@dataclass
class RenderContext:
    device: torch.device
    assets: AssetStore
    nets: NetRegistry
    chunk_px: int = 262144  # pixels evaluated per network call; bounds VRAM
    # Finds a layer of the document by id, for masks made from another layer; None: no document.
    find_layer: Callable[[str], Layer | None] | None = None
    # Changes exactly when a layer's picture as it looks would; image inputs made from a layer keep
    # that picture until it does. None: kept while the layer object stays the same.
    picture_key: Callable[[Layer], str | None] | None = None
    pictures: dict = field(default_factory=dict)  # layer id -> (key, (H, W, 4) picture)
    effect_cache: dict | None = None  # export only: (layer id, pixel region) -> whole-canvas result of effects whose padding takes in half the canvas or more
    # The document: for drawing what a group holds, and type, whose size is in its canvas's points; None: none.
    doc: Callable[[], Document] | None = None


def layer_finder(layers: list[Layer]) -> Callable[[str], Layer | None]:
    return lambda layer_id: next((l for l in layers if l.id == layer_id), None)


def of_doc(ctx: RenderContext, doc: Document) -> RenderContext:
    """A context like `ctx` that reads this document's layers, keeping no pictures of others."""
    return dataclasses.replace(ctx, find_layer=layer_finder(doc.layers), doc=lambda: doc, picture_key=None, pictures={})


class RenderCancelled(Exception):
    pass


def build_inputs(spec: NetworkSpec, lxy: torch.Tensor, ctx: RenderContext, canvas_aspect: float, px_size: float) -> torch.Tensor:
    """Layer-space coords (N, 2) -> network inputs (N, n_inputs).

    Column order: the input expressions in list order, then image inputs in list order.
    """
    p = spec.coord_scale * lxy
    x, y = p[:, 0], p[:, 1]
    cols = []
    for source in spec.inputs:
        value = expr.evaluate(source, x, y)
        if spec.normalize_inputs:
            mid, half = expr.value_range(source)
            value = (value - mid) / half
        cols.append(value)

    for image_input in spec.image_inputs:
        cols.extend(image_input.gain * c for c in _image_columns(image_input, lxy, ctx, canvas_aspect, px_size))

    return torch.stack(cols, dim=1)


def _image_columns(image_input, lxy: torch.Tensor, ctx: RenderContext, canvas_aspect: float, px_size: float) -> list[torch.Tensor]:
    """One image input at layer-space points (N, 2): its columns, before gain, centred near 0."""
    channels = image_input.channels
    fit_aspect, scale, ox, oy = image_input.fit or (canvas_aspect, 1.0, 0.0, 0.0)
    if image_input.layer:
        picture = _layer_picture(image_input.layer, canvas_aspect, ctx)
        if picture is None:  # the layer is gone
            return [torch.zeros_like(lxy[:, 0])] * (1 if channels == "grey" else 3 if channels == "rgb" else 4)
        grid = torch.stack([(scale * lxy[:, 0] + ox) / canvas_aspect, scale * lxy[:, 1] + oy], dim=1).reshape(1, -1, 1, 2).to(picture.dtype)
        sampled = torch.nn.functional.grid_sample(picture.permute(2, 0, 1).unsqueeze(0), grid, align_corners=False)
        sampled = sampled[0, :, :, 0].T  # (N, 4)
        alpha = sampled[:, 3]
        rgb = [(sampled[:, c] - 0.5) * alpha for c in range(3)]
        grey = (sampled[:, :3].mean(dim=1) - 0.5) * alpha
    else:
        # Images are placed in unscaled layer space, like image layers, so they line up with the canvas.
        sampled = sample_image(ctx.assets, image_input.asset, lxy.unsqueeze(0), fit_aspect, px_size)[0]
        hx, hy = image_extent(*ctx.assets.size(image_input.asset), fit_aspect)
        inside = (lxy[:, 0].abs() <= hx) & (lxy[:, 1].abs() <= hy)
        mean = ctx.assets.mean_grey(image_input.asset)
        alpha = sampled[:, 3]
        rgb = [(sampled[:, c] - mean) * inside for c in range(3)]
        grey = (sampled[:, :3].mean(dim=1) - mean) * inside
    if channels == "grey":
        return [grey]
    return rgb + ([alpha - 0.5] if channels == "rgba" else [])


def _looks(source: Layer, canvas: Canvas, region: Region, ctx: RenderContext) -> tuple[torch.Tensor, torch.Tensor]:
    """A layer's colour (H, W, 3) and alpha (H, W) as the canvas shows them before its mask and
    opacity: its effects, colour ones included (padded by their reach, as `layer_rgba` does)."""
    from ..composite.compositor import _with_effects
    from ..effects.registry import active_effects

    fx = active_effects(source)
    if fx:
        content = _with_effects(source, fx, canvas, region, ctx, None)
        return content[..., :3], content[..., 3]
    rgba = render_layer(source, canvas, region, ctx)
    return rgba[..., :3], rgba[..., 3]


def _layer_picture(layer_id: str, aspect: float, ctx: RenderContext) -> torch.Tensor | None:
    """A layer's picture as it looks over the whole canvas, (H, W, 4), straight alpha: colour
    settings and effects applied, alpha times its mask. None when there is no such layer."""
    source = ctx.find_layer(layer_id) if ctx.find_layer is not None else None
    if source is None:
        return None
    key = (ctx.picture_key(source) if ctx.picture_key is not None else id(source), aspect)
    hit = ctx.pictures.get(layer_id)
    if hit is not None and hit[0] == key:
        return hit[1]
    w, h = (PICTURE_PX, max(1, round(PICTURE_PX / aspect))) if aspect >= 1 else (max(1, round(PICTURE_PX * aspect)), PICTURE_PX)
    canvas = ctx.doc().canvas if ctx.doc is not None else Canvas(w, h)  # the real one: type is measured on it
    region = canvas_region(canvas, w, h)
    rgb, alpha = _looks(source, canvas, region, ctx)
    mask = render_mask(source, canvas, region, ctx)
    if mask is not None:
        alpha = alpha * mask
    picture = torch.cat([rgb, alpha.unsqueeze(-1)], dim=-1)
    ctx.pictures[layer_id] = (key, picture)
    return picture


def _hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    """Hue in turns, any real number (period 1); saturation and value in 0..1."""
    h6, s, v = hsv[:, 0] * 6.0, hsv[:, 1], hsv[:, 2]

    def channel(n: float) -> torch.Tensor:
        k = (n + h6) % 6.0
        return v - v * s * torch.clamp(torch.minimum(torch.minimum(k, 4.0 - k), torch.ones_like(k)), min=0.0)

    return torch.stack([channel(5.0), channel(3.0), channel(1.0)], dim=1)


def _gradient_stops(stops: list[tuple[float, str]], loop: bool) -> tuple[list[float], list[tuple[float, float, float]]]:
    stops = sorted(stops, key=lambda stop: stop[0])
    pos = [float(p) for p, _ in stops]
    cols = [parse_hex(c) for _, c in stops]
    if loop:
        # After the last stop the colour blends back to the first. Stops spread over the whole
        # range would leave that blend no room (and a jump), so they are squeezed to leave a
        # share of one segment's size for it.
        n = len(pos)
        span = pos[-1] - pos[0]
        room = 1.0 - 1.0 / n
        if span > room:
            pos = [pos[0] + (p - pos[0]) * room / span for p in pos]
        pos.append(pos[0] + 1.0)
        cols.append(cols[0])
    return pos, cols


def _gradient_colours(t: torch.Tensor, stops: list[tuple[float, str]], loop: bool = False, space: str = "rgb") -> torch.Tensor:
    """Gradient colours (N, 3) at t (N,): t in 0..1 (clamped), or with `loop` any real number wrapped
    into one turn. `space` "oklab" or "evenlab" mixes between stops there."""
    from . import colour_space as cs

    pos_l, cols_l = _gradient_stops(stops, loop)
    pos = torch.tensor(pos_l, dtype=t.dtype, device=t.device)
    cols = torch.tensor(cols_l, dtype=t.dtype, device=t.device)
    if loop:
        t = t % 1.0
        t = torch.where(t < pos[0], t + 1.0, t)
    into, back = cs.MIX_SPACES.get(space, (None, None))
    if into:
        cols = into(cols)
    i = torch.searchsorted(pos, t.contiguous(), right=True).clamp(1, len(pos) - 1)
    p0, p1 = pos[i - 1], pos[i]
    w = ((t - p0) / (p1 - p0).clamp_min(1e-12)).clamp(0.0, 1.0)
    mixed = cols[i - 1] + (cols[i] - cols[i - 1]) * w.unsqueeze(1)
    return back(mixed) if back else mixed


def render_fill(layer: FillLayer, lxy: torch.Tensor, canvas_aspect: float) -> torch.Tensor:
    """Layer-space coords (..., 2) -> straight-alpha RGBA (..., 4)."""
    if layer.fill == "solid":
        colour = torch.tensor(parse_hex_alpha(layer.color), dtype=torch.float32, device=lxy.device)
        return colour.expand(*lxy.shape[:-1], 4).contiguous()
    if layer.fill == "linear":
        t = (lxy[..., 0] / canvas_aspect + 1.0) / 2.0
    else:
        t = torch.linalg.vector_norm(lxy, dim=-1)
    stops = sorted(layer.stops, key=lambda stop: stop[0])
    pos = torch.tensor([p for p, _ in stops], dtype=torch.float32, device=lxy.device)
    cols = torch.tensor([parse_hex_alpha(c) for _, c in stops], dtype=torch.float32, device=lxy.device)
    cols = torch.cat([cols[:, :3] * cols[:, 3:], cols[:, 3:]], dim=1)  # blended premultiplied, so fading out does not darken
    i = torch.searchsorted(pos, t.contiguous(), right=True).clamp(1, len(stops) - 1)
    w = ((t - pos[i - 1]) / (pos[i] - pos[i - 1]).clamp_min(1e-12)).clamp(0.0, 1.0).unsqueeze(-1)
    mixed = cols[i - 1] + (cols[i] - cols[i - 1]) * w
    alpha = mixed[..., 3:]
    return torch.cat([torch.where(alpha > 0, mixed[..., :3] / alpha.clamp_min(1e-12), mixed[..., :3]), alpha], dim=-1)


def to_rgba(raw: torch.Tensor, spec: NetworkSpec) -> torch.Tensor:
    """Network output (N, C) -> straight-alpha RGBA (N, 4). Colour channels first, then alpha if
    the network has it (see net/cppn.py output_kinds for what each channel holds)."""
    from . import colour_space as cs

    if spec.output == "hsv":
        rgb = _hsv_to_rgb(torch.cat([raw[:, :1] * cs.HUE_SCALE, raw[:, 1:3]], dim=1))
    elif spec.output == "oklab":
        lab = torch.cat([cs.grey_lightness(raw[:, :1]), raw[:, 1:3] * cs.OKLAB_AB_RANGE], dim=1)
        rgb = cs.oklab_to_srgb(lab)
    elif spec.output == "evenlab":
        lab = torch.cat([cs.grey_lightness_even(raw[:, :1]), raw[:, 1:3] * cs.EVENLAB_AB_RANGE], dim=1)
        rgb = cs.evenlab_to_srgb(lab)
    elif spec.output == "mono":
        t = raw[:, 0] * cs.LOOP_SCALE if spec.gradient_loop else raw[:, 0]
        rgb = _gradient_colours(t, spec.gradient, spec.gradient_loop, spec.gradient_space)
    else:
        rgb = raw[:, :3]
    alpha = raw[:, -1:] if spec.alpha else torch.ones_like(rgb[:, :1])
    return torch.cat([rgb, alpha], dim=1)


def render_layer(
    layer: Layer,
    canvas: Canvas,
    region: Region,
    ctx: RenderContext,
    should_cancel: Callable[[], bool] | None = None,
) -> torch.Tensor:
    """(H, W, 4) float32 in [0, 1]. A group's is what it holds, composited by itself."""
    if isinstance(layer, GroupLayer):
        from ..composite.compositor import group_pixels

        return group_pixels(layer, ctx.doc().layers if ctx.doc is not None else [], canvas, region, ctx, should_cancel)
    if isinstance(layer, TextLayer):
        from ..text.render import render_text

        return render_text(layer, canvas, region, ctx.device)
    lxy = to_layer_space(region_grid(region, ctx.device), layer.transform)
    px = pixel_size(region) / layer.transform.scale
    aspect = canvas.width_px / canvas.height_px

    if isinstance(layer, ImageLayer):
        return sample_image(ctx.assets, layer.asset, lxy, aspect, px, layer.frame)
    if isinstance(layer, FillLayer):
        return render_fill(layer, lxy, aspect)

    assert isinstance(layer, CPPNLayer)
    spec = layer.net
    net = ctx.nets.get(layer)
    z = torch.tensor(layer.z, dtype=torch.float32, device=ctx.device)
    flat = lxy.reshape(-1, 2)
    n = flat.shape[0]
    out = torch.empty(n, 4, dtype=torch.float32, device=ctx.device)

    chunk, start = ctx.chunk_px, 0
    with torch.inference_mode():
        while start < n:
            if should_cancel is not None and should_cancel():
                raise RenderCancelled()
            size = min(chunk, n - start)
            try:
                part = flat[start : start + size]
                out[start : start + size] = to_rgba(net(build_inputs(spec, part, ctx, aspect, px), z), spec)
            except torch.OutOfMemoryError:
                # Another app (or a training run) may be holding VRAM: retry this chunk at half the size.
                if ctx.device.type == "cuda":
                    torch.cuda.empty_cache()
                chunk = size // 2
                if chunk < MIN_CHUNK_PX:
                    raise
                continue
            start += size
    return out.reshape(region.height, region.width, 4)


def render_mask(
    layer: Layer, canvas: Canvas, region: Region | None, ctx: RenderContext, apply_invert: bool = True, depth: int = 0, at=None
) -> torch.Tensor | None:
    """(H, W) in [0, 1], or None when the layer has no mask. The preview asks for the mask as stored
    (`apply_invert=False`) and inverts it on the GPU, so the toggle never waits on a render.
    `at` = (xy, px): instead of a region, the document points (H, W, 2) to read the mask at, about
    px apart; for a mask of pixels only (not one read from a layer)."""
    mask = layer.mask
    if mask is None:
        return None
    if mask.layer:
        if at is not None:
            raise ValueError("a mask read from a layer is drawn over a region")
        value = _layer_mask(layer, canvas, region, ctx, depth)
        return 1.0 - value if mask.invert and apply_invert else value
    xy, px = at if at is not None else (region_grid(region, ctx.device), pixel_size(region))
    px = px / mask.transform.scale
    if mask.linked:
        frame = mask_frame(layer)
        xy = to_layer_space(xy, frame)
        px /= frame.scale
    # past its picture's edge (one that moved with its layer) a painted mask goes on as it is at the edge
    painted = mask.fill > 0 and not ctx.assets.has_alpha(mask.asset)
    lxy, aspect = to_layer_space(xy, mask.transform), canvas.width_px / canvas.height_px
    sampled = sample_image(ctx.assets, mask.asset, lxy, aspect, px, extend=painted)

    grey = sampled[..., :3].mean(dim=-1)
    if mask.channel in RGB:
        value = sampled[..., RGB.index(mask.channel)] * sampled[..., 3]
    elif mask.channel == "alpha":
        # A mask exported without an alpha channel is read as a greyscale mask instead.
        value = sampled[..., 3] if ctx.assets.has_alpha(mask.asset) else grey
    else:
        value = grey * sampled[..., 3]
    return 1.0 - value if mask.invert and apply_invert else value


def _layer_mask(layer: Layer, canvas: Canvas, region: Region, ctx: RenderContext, depth: int) -> torch.Tensor:
    """A mask read from a layer's picture as it looks: effects applied (colour ones included), alpha
    times its own mask (unless it is the layer being masked). A layer that is gone shows everything."""
    mask = layer.mask
    own = mask.layer == layer.id
    source = layer if own else (ctx.find_layer(mask.layer) if ctx.find_layer is not None else None)
    if source is None or depth >= MAX_MASK_DEPTH:
        return torch.ones(region.height, region.width, dtype=torch.float32, device=ctx.device)
    rgb, alpha = _looks(source, canvas, region, ctx)
    if not own:
        below = render_mask(source, canvas, region, ctx, depth=depth + 1)
        if below is not None:
            alpha = alpha * below
    if mask.channel == "alpha":
        return alpha
    if mask.channel in RGB:
        return rgb[..., RGB.index(mask.channel)] * alpha
    return rgb.mean(dim=-1) * alpha
