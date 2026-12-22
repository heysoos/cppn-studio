"""Tile-by-tile export of the composite, or of each layer on its own.

Each tile is a region of the canvas, so the result matches the preview. Network evaluation is
bounded by RenderContext.chunk_px and TIFF tiles stream to disk, so neither VRAM nor RAM caps
the output size.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..composite.compositor import composite_region, flatten, groups, layer_rgba
from ..document.groups import Order, in_target, is_group
from ..document.model import Canvas, Document
from ..net.coords import Region, canvas_region, iter_tiles
from ..render.layer import RenderCancelled, RenderContext
from .options import ExportCancelled, ExportOptions, check, written_tile
from .writer import write_png, write_tiff

Progress = Callable[[int, int], None]
Cancel = Callable[[], bool]


def _supersampled(render: Callable[[Region], torch.Tensor], sub: Region, s: int) -> torch.Tensor:
    """Render `sub` at s times the resolution and average s x s blocks (alpha-weighted)."""
    if s == 1:
        return render(sub)
    rgba = render(Region(sub.x0, sub.y0, sub.x1, sub.y1, sub.width * s, sub.height * s))
    alpha = rgba[..., 3:4]
    premultiplied = torch.cat([rgba[..., :3] * alpha, alpha], dim=-1)
    pooled = F.avg_pool2d(premultiplied.permute(2, 0, 1).unsqueeze(0), s)[0].permute(1, 2, 0)
    a = pooled[..., 3:4]
    rgb = torch.where(a > 0, pooled[..., :3] / a.clamp_min(1e-8), torch.zeros_like(pooled[..., :3]))
    return torch.cat([rgb, a], dim=-1)


def _write(
    path: Path,
    opts: ExportOptions,
    canvas: Canvas,
    render: Callable[[Region], torch.Tensor],
    keep_alpha: bool,
    on_tile: Callable[[], None],
    should_cancel: Cancel | None,
) -> None:
    """Render every tile through `render` (region -> straight-alpha RGBA) and write the file atomically."""
    tile = written_tile(opts)
    channels = 4 if keep_alpha else 3
    eight_bit = opts.format == "png8"
    full = 255.0 if eight_bit else 65535.0
    dtype = np.uint8 if eight_bit else np.uint16

    def tiles() -> Iterator[tuple[int, int, np.ndarray]]:
        for px0, py0, sub in iter_tiles(canvas_region(canvas, opts.width, opts.height), tile):
            if should_cancel is not None and should_cancel():
                raise ExportCancelled()
            try:
                rgba = _supersampled(render, sub, opts.supersample)
            except RenderCancelled as e:
                raise ExportCancelled() from e
            pixels = rgba if keep_alpha else flatten(rgba, canvas.background)
            arr = torch.round(pixels.clamp(0.0, 1.0) * full).cpu().numpy().astype(dtype)
            on_tile()  # before the yield: the writer stops pulling after the last tile, so code after it would not run
            yield px0, py0, arr

    def padded() -> Iterator[np.ndarray]:
        for _, _, arr in tiles():
            if arr.shape[:2] != (tile, tile):  # TIFF tiles are all full size; edge tiles are zero-padded
                full_tile = np.zeros((tile, tile, channels), dtype)
                full_tile[: arr.shape[0], : arr.shape[1]] = arr
                arr = full_tile
            yield arr

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        if eight_bit:
            image = np.zeros((opts.height, opts.width, channels), np.uint8)
            for px0, py0, arr in tiles():
                image[py0 : py0 + arr.shape[0], px0 : px0 + arr.shape[1]] = arr
            write_png(part, image, opts.dpi)
        else:
            write_tiff(part, padded(), opts.width, opts.height, channels, tile, opts.dpi, big=opts.format == "bigtiff16")
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _tile_count(opts: ExportOptions) -> int:
    tile = written_tile(opts)
    return -(-opts.width // tile) * -(-opts.height // tile)


def export_document(
    doc: Document,
    ctx: RenderContext,
    path: Path,
    opts: ExportOptions,
    progress: Progress | None = None,
    should_cancel: Cancel | None = None,
) -> None:
    """Export the composite. Without opts.alpha it is flattened onto the canvas background (white if none)."""
    check(opts, doc.canvas)
    ctx = dataclasses.replace(ctx, effect_cache={})  # layers whose effects read far are processed once per export
    total, done = _tile_count(opts), 0

    def on_tile() -> None:
        nonlocal done
        done += 1
        if progress is not None:
            progress(done, total)

    _write(
        Path(path),
        opts,
        doc.canvas,
        lambda region: composite_region(doc, region, ctx, should_cancel),
        opts.alpha,
        on_tile,
        should_cancel,
    )


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "layer"


def _clipped_rgba(doc: Document, layer, region, ctx, should_cancel):
    """A layer as its own file: opacity left out, and for a clipped layer the shape of its base baked in."""
    rgba = layer_rgba(layer, doc.canvas, region, ctx, bake_opacity=False, should_cancel=should_cancel)
    base = next((b for b, clipped in groups(doc.layers) if any(c is layer for c in clipped)), None)
    if base is None:
        return rgba
    shape = layer_rgba(base, doc.canvas, region, ctx, should_cancel=should_cancel)[..., 3:4] if base.visible else 0.0
    return torch.cat([rgba[..., :3], rgba[..., 3:4] * shape], dim=-1)


def export_layers(
    doc: Document,
    ctx: RenderContext,
    out_dir: Path,
    opts: ExportOptions,
    progress: Progress | None = None,
    should_cancel: Cancel | None = None,
) -> list[Path]:
    """Export each visible layer as its own RGBA file, plus manifest.json, for restacking elsewhere. A group
    has no file: the manifest gives the groups each layer is in, outermost first, with their own look.

    Baked in: the layer's transform, effects and mask (as alpha). Not baked: opacity
    and blend mode, which are recorded in the file name and the manifest.
    """
    opts = dataclasses.replace(opts, alpha=True)
    check(opts, doc.canvas)
    ctx = dataclasses.replace(ctx, effect_cache={})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".png" if opts.format == "png8" else ".tif"
    tree = Order(doc.layers)
    around = {layer.id: tree.above(layer)[::-1] for layer in doc.layers}
    visible = [
        (order, layer) for order, layer in enumerate(doc.layers)
        if layer.visible and not is_group(layer) and not layer.target and not any(in_target(tree, g) for g in around[layer.id]) and all(g.visible for g in around[layer.id])
    ]
    total, done = _tile_count(opts) * len(visible), 0

    def on_tile() -> None:
        nonlocal done
        done += 1
        if progress is not None:
            progress(done, total)

    written: list[Path] = []
    manifest = []
    try:
        for order, layer in visible:
            name = f"{order:02d}_{_slug(layer.name)}_{layer.blend}_{round(layer.opacity * 100):03d}{ext}"
            _write(
                out_dir / name,
                opts,
                doc.canvas,
                lambda region, layer=layer: _clipped_rgba(doc, layer, region, ctx, should_cancel),
                True,
                on_tile,
                should_cancel,
            )
            written.append(out_dir / name)
            entry = {"file": name, "name": layer.name, "blend": layer.blend, "opacity": layer.opacity, "order": order}
            if around[layer.id]:
                entry["groups"] = [{"id": g.id, "name": g.name, "blend": g.blend, "opacity": g.opacity} for g in around[layer.id]]
            manifest.append(entry)
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return written
