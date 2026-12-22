"""Selections made of pixels: Ctrl-click on a layer's picture, and Quick mask's strokes.

A selection's picture is a grey raster on the canvas's own pixels, cut down to what is selected, kept
as an asset like any other (paint/selection.py reads it). Every change makes a new one, so undo goes
back to the old; those that no step, copied layer, image of the document or open window has left are
deleted.
"""

from __future__ import annotations

import math
import re

import numpy as np
import torch

from ..composite.compositor import layer_rgba
from ..document.model import CPPNLayer, Document
from ..document.serialize import doc_to_json
from ..effects.registry import active_effects
from ..net.coords import canvas_region, subregion
from ..paint import brush, selection as marquee
from ..render.layer import render_mask

MODES = ("new", "add", "subtract", "intersect")
MAX_PIXELS = 100_000_000  # a larger canvas has its selections drawn coarser
STRIP_PIXELS = 1 << 24  # of a layer looked at at once
SWEEP_EVERY = 16  # pictures made between two looks for ones no longer used
IN_MEMORY = 2  # pictures whose pixels are kept in memory; the others are read from their files
WEAK = "No pixels are more than 50% selected, so the selection has no outline."

_ID = re.compile(r"[0-9a-f]{16}")


class SelectionOps:
    """The commands that make a selection of pixels; a part of Session."""

    # ---------------------------------------------------------------- commands

    def _op_select_pixels(self, doc, cmd):
        """Select what a layer shows (its alpha after effects and mask, not its opacity), or its mask
        (`on="mask"`). `mode`: "new", or "add" to, "subtract" from or "intersect" with the selection."""
        from .session import CommandError, _find

        layer, on, mode = _find(doc, cmd["id"]), cmd.get("on", "layer"), cmd.get("mode", "new")
        if on not in ("layer", "mask") or mode not in MODES:
            raise CommandError(f"select_pixels takes on: layer or mask, and mode: one of {MODES}")
        if on == "mask" and layer.mask is None:
            raise CommandError("this layer has no mask")
        label = "Select pixels"
        shown = self._shown(doc, layer, on)
        if not shown.any():
            self.notes.append(f"{layer.name} is empty: nothing to select." if on == "layer" else f"The mask of {layer.name} is black: nothing to select.")
            return label, None, {}
        if mode != "new" and doc.selection is not None:  # (with no selection every mode makes one, as with the marquee)
            before = np.zeros_like(shown)
            grey, x0, y0 = self._as_picture(doc, doc.selection)
            before[y0:y0 + grey.shape[0], x0:x0 + grey.shape[1]] = grey
            if mode == "add":
                shown = np.maximum(before, shown)
            elif mode == "intersect":
                shown = np.minimum(before, shown)
            else:
                a, b = torch.from_numpy(before).float(), torch.from_numpy(shown).float()
                shown = (a * (255.0 - b) / 255.0).round().to(torch.uint8).numpy()
        doc.selection = self._selected(doc, shown, 0, 0)
        if doc.selection is None:
            self.notes.append("Nothing is selected now.")
        elif int(shown.max()) < 128:
            self.notes.append(WEAK)
        return label, None, {}

    def _paint_selection(self, doc, points, size, feather, opacity, erase, tip, flow, seed):
        """A brush stroke that selects, or with `erase` deselects, what it covers (Quick mask)."""
        label = "Subtract from selection" if erase else "Add to selection"
        w, h, aspect = *self._grid(doc), doc.canvas.width_px / doc.canvas.height_px
        px = torch.stack([(points[:, 0] + aspect) / (2 * aspect) * w, (points[:, 1] + 1.0) / 2.0 * h], dim=1).tolist()
        hit = brush._coverage((h, w), px, size / 2 * h / 2.0, feather, self.device, tip, flow, seed)
        if hit is None or (erase and doc.selection is None):
            return label, None, {}
        (sx0, sy0, sx1, sy1), cover = hit
        grey, x0, y0 = self._as_picture(doc, doc.selection)
        if grey.size == 0:
            x0, y0 = sx0, sy0
        if not erase:  # room for the stroke
            bx0, by0 = min(x0, sx0), min(y0, sy0)
            bx1, by1 = max(x0 + grey.shape[1], sx1), max(y0 + grey.shape[0], sy1)
            room = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
            room[y0 - by0:y0 - by0 + grey.shape[0], x0 - bx0:x0 - bx0 + grey.shape[1]] = grey
            grey, x0, y0 = room, bx0, by0
        # the part of the stroke that is on the picture
        cx0, cy0, cx1, cy1 = max(sx0, x0), max(sy0, y0), min(sx1, x0 + grey.shape[1]), min(sy1, y0 + grey.shape[0])
        if cx1 <= cx0 or cy1 <= cy0:
            return label, None, {}
        part = (cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0), cover[cy0 - sy0:cy1 - sy0, cx0 - sx0:cx1 - sx0]
        painted = brush.paint_grey(grey, [], 0.0, 0.0, opacity, 0.0 if erase else 1.0, hit=part)
        if np.array_equal(painted, grey):
            return label, None, {}
        doc.selection = self._selected(doc, painted, x0, y0)
        return label, None, {}

    # ----------------------------------------------------------------- pictures

    def _grid(self, doc: Document) -> tuple[int, int]:
        """(width, height) of the raster selections are drawn on: the canvas's own pixels."""
        w, h = doc.canvas.width_px, doc.canvas.height_px
        k = min(1.0, math.sqrt(MAX_PIXELS / (w * h)))
        return (w, h) if k == 1.0 else (max(1, int(w * k)), max(1, int(h * k)))

    def _shown(self, doc: Document, layer, on: str) -> np.ndarray:
        """(H, W) uint8 on the grid: how much of each pixel the layer shows, or its mask."""
        w, h = self._grid(doc)
        out = np.empty((h, w), np.uint8)
        whole = canvas_region(doc.canvas, w, h)
        # a network without transparency fills the canvas: no need to draw it to know
        full = on == "mask" or (isinstance(layer, CPPNLayer) and not layer.net.alpha and not active_effects(layer))
        rows = max(256, STRIP_PIXELS // w)
        with torch.no_grad():
            for y in range(0, h, rows):
                region = subregion(whole, 0, y, w, min(rows, h - y))
                if full:
                    alpha = render_mask(layer, doc.canvas, region, self.ctx)
                    if alpha is None:
                        alpha = torch.ones(region.height, w)
                else:
                    alpha = layer_rgba(layer, doc.canvas, region, self.ctx, bake_opacity=False)[..., 3]
                out[y:y + region.height] = (alpha.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        return out

    def _as_picture(self, doc: Document, chosen: dict | None) -> tuple[np.ndarray, int, int]:
        """A selection as a grey raster on the grid, only as large as it reaches: (pixels, left, top).
        One that is a picture on the grid already comes back as it is."""
        nothing = np.zeros((0, 0), np.uint8), 0, 0
        if chosen is None:
            return nothing
        w, h, aspect = *self._grid(doc), doc.canvas.width_px / doc.canvas.height_px
        to_px = lambda box: ((box[0] + aspect) / (2 * aspect) * w, (box[1] + 1.0) / 2.0 * h, (box[2] + aspect) / (2 * aspect) * w, (box[3] + 1.0) / 2.0 * h)  # noqa: E731
        if chosen["shape"] == "pixels" and not chosen.keys() & {"matrix", "more", "invert"} and not self.ctx.assets.has_alpha(chosen["asset"]):
            edges = to_px(chosen["box"])
            x0, y0, x1, y1 = (round(v) for v in edges)
            arr = self.ctx.assets.image(chosen["asset"])
            on_grid = max(abs(a - b) for a, b in zip(edges, (x0, y0, x1, y1))) < 1e-3 and arr.shape[:2] == (y1 - y0, x1 - x0)
            if on_grid and arr.dtype == np.uint8 and 0 <= x0 and 0 <= y0 and x1 <= w and y1 <= h:
                return arr[..., 0], x0, y0
        box = marquee.bounds(chosen)
        fx0, fy0, fx1, fy1 = to_px(box) if box is not None else (0, 0, w, h)
        x0, y0, x1, y1 = max(0, math.floor(fx0)), max(0, math.floor(fy0)), min(w, math.ceil(fx1)), min(h, math.ceil(fy1))
        if x1 <= x0 or y1 <= y0:
            return nothing
        cover = marquee.window_coverage(chosen, w, h, aspect, (x0, y0, x1 - x0, y1 - y0), self.device, self.ctx.assets)
        return np.rint(cover * 255.0).astype(np.uint8), x0, y0

    def _selected(self, doc: Document, grey: np.ndarray, x0: int, y0: int) -> dict | None:
        """The selection that a grey raster at (x0, y0) of the grid holds: a picture of the part that is
        selected with a clear pixel around it (its edge then fades as the rest does when it is moved or
        magnified), the canvas's rectangle when that is all of it, None when it is none of it."""
        w, h, aspect = *self._grid(doc), doc.canvas.width_px / doc.canvas.height_px
        rows, cols = np.flatnonzero(grey.any(axis=1)), np.flatnonzero(grey.any(axis=0))
        if not len(rows):
            return None
        if grey.shape == (h, w) and grey.min() == 255:
            return {"shape": "rect", "box": [-aspect, -1.0, aspect, 1.0]}
        gx0, gy0 = max(0, x0 + int(cols[0]) - 1), max(0, y0 + int(rows[0]) - 1)
        gx1, gy1 = min(w, x0 + int(cols[-1]) + 2), min(h, y0 + int(rows[-1]) + 2)
        cut = np.zeros((gy1 - gy0, gx1 - gx0), np.uint8)
        r0, r1, c0, c1 = max(gy0, y0), min(gy1, y0 + grey.shape[0]), max(gx0, x0), min(gx1, x0 + grey.shape[1])
        cut[r0 - gy0:r1 - gy0, c0 - gx0:c1 - gx0] = grey[r0 - y0:r1 - y0, c0 - x0:c1 - x0]
        box = [gx0 / w * 2 * aspect - aspect, gy0 / h * 2.0 - 1.0, gx1 / w * 2 * aspect - aspect, gy1 / h * 2.0 - 1.0]
        return {"shape": "pixels", "asset": self._keep_picture(cut), "box": box}

    def _one_picture(self, doc: Document, chosen: dict | None) -> dict | None:
        """The selection with no more than one picture in it, which is all the canvas can draw exactly."""
        if len(marquee.pictures(chosen)) < 2:
            return chosen
        return self._selected(doc, *self._as_picture(doc, chosen))

    def _keep_picture(self, grey: np.ndarray) -> str:
        """Store a selection's picture, and let go of the ones nothing needs any more."""
        assets = self.ctx.assets
        store, made = self.__dict__.setdefault("_selection_pictures", (assets, []))
        if store is not assets:  # another project
            made = []
            self._selection_pictures = (assets, made)
        known = len(assets.ids())
        new = assets.add_array(grey)
        if len(assets.ids()) > known:  # an image that was there already is someone else's to delete
            made.append(new)
        for old in made[:-IN_MEMORY]:
            assets.rest(old)
        # (not in a batch or a trial: steps it pushed out of the history come back if it fails)
        if len(made) % SWEEP_EVERY == 0 and not (self._applying_gesture or "").startswith(("batch-", "trial-")):
            used = self._assets_in_use() | {new}
            for asset in [a for a in made if a not in used]:
                assets.remove(asset)
                made.remove(asset)
        return new

    def _assets_in_use(self) -> set[str]:
        """Every image the document, its history, what was copied or an open window may still ask for."""
        texts = [doc_to_json(self.doc)]
        for e in self.steps():
            for entry in (e, *e.redo):
                texts += [entry.before, entry.after]
        used = {i for text in set(texts) for i in _ID.findall(text)}
        for item in self._clipboard if isinstance(self._clipboard, list) else ():
            used.update(item.images)
        return used.union(*self.remembered.values())
