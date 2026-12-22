"""Small pictures of the steps in the undo history, for the History window.

Each is of the document as it was just after the step, drawn without going there: from the step's
own copy of the document and the weights the steps around it kept. They are drawn one at a time when
the engine has nothing else to do, and drawing stops as soon as something else is waiting: between
networks, between the chunks of one, and between strips of an image.
"""

from __future__ import annotations

import io
from collections import OrderedDict
from collections.abc import Callable

import numpy as np
import torch
from PIL import Image

from ..assets.store import AssetStore, _halve
from ..composite.compositor import composite_region, flatten
from ..net.coords import canvas_region
from ..net.cppn import NetRegistry, shape_signature
from ..render.layer import RenderCancelled, RenderContext, layer_finder

BOX = (108, 72)  # a picture's largest width and height: twice what the window shows, for dense screens
CHUNK_PX = 32768
STRIP = 128  # rows of an image halved between two looks at what is waiting; even, so strips join without a seam
KEPT_IMAGES = 4


class _Images:
    """The project's images, with coarse levels of its own: the store keeps every level it makes, and
    a level for each of 200 strokes would fill the memory. Only the last few images' are kept here;
    most strokes change little of an image, so strips the same in one of those are copied from it."""

    def __init__(self, store: AssetStore):
        self.store = store
        self.check: Callable[[], None] = lambda: None
        self._levels: OrderedDict[str, list[np.ndarray]] = OrderedDict()

    def __getattr__(self, name):
        return getattr(self.store, name)

    def image(self, asset_id: str, level: int = 0) -> np.ndarray:
        if level == 0:
            return self.store.image(asset_id)
        levels = self._levels.setdefault(asset_id, [self.store.image(asset_id)])
        self._levels.move_to_end(asset_id)
        while len(self._levels) > KEPT_IMAGES:
            self._levels.popitem(last=False)
        while len(levels) <= level:
            levels.append(self._halved(levels, len(levels)))
        return levels[level]

    def _halved(self, levels: list[np.ndarray], level: int) -> np.ndarray:
        arr = levels[-1]
        near = [o for o in reversed(self._levels.values()) if o is not levels and len(o) > level and o[level - 1].shape == arr.shape and o[level - 1].dtype == arr.dtype]
        parts = []
        for r0 in range(0, arr.shape[0], STRIP):
            self.check()
            rows = arr[r0 : r0 + STRIP]
            same = next((o for o in near if np.array_equal(rows, o[level - 1][r0 : r0 + STRIP])), None)
            half = slice(r0 // 2, (r0 + len(rows) + 1) // 2)
            parts.append(same[level][half] if same is not None else _halve(rows))
        return np.concatenate(parts)


class _Nets:
    """The networks with the weights they had just after a step."""

    def __init__(self, session, step_id: int, check: Callable[[], None], built: dict):
        self.session, self.step_id, self.check, self.built = session, step_id, check, built
        self.lent: set[str] = set()  # networks of the document's own, given a step's settings

    def get(self, layer):
        self.check()
        weights = self.session.step_weights(self.step_id, layer.id)
        net = self._live(layer) if weights is None else self._kept(layer, weights)

        def run(inputs, z):
            self.check()
            return net(inputs, z)

        return run

    def _live(self, layer):
        now = self.session.find_layer(layer.id)
        if now is None or shape_signature(now.net) != shape_signature(layer.net):
            raise LookupError(f"the weights {layer.name!r} had are not known")
        self.lent.add(layer.id)
        return self.session.ctx.nets.get(layer)

    def _kept(self, layer, weights: dict):
        nets, of = self.built.get(layer.id, (None, None))
        if of is not weights:  # a network is made once for all the steps it has the same weights in
            nets = NetRegistry(self.session.device)
            nets.load_state(layer, weights)
            self.built[layer.id] = (nets, weights)
        return nets.get(layer)


class StepPictures:
    def __init__(self, session):
        self.session = session
        self.kept: dict[int, tuple[int, bytes]] = {}  # step id -> (its version, a WebP file; empty: could not be drawn)
        self._images: _Images | None = None
        self._built: dict = {}

    def rest(self) -> None:
        """Let go of what is only of use while there are pictures to draw."""
        self._images, self._built = None, {}

    def draw_next(self, busy: Callable[[], bool]) -> bool:
        """Draw the missing picture nearest to where the document is, unless something comes up (`busy`).
        Pictures of steps that are gone are dropped. False when there was nothing to draw."""
        steps = self.session.steps()
        ids = {e.id for e in steps}
        self.kept = {i: p for i, p in self.kept.items() if i in ids}
        at = len(self.session._undo)
        missing = [(abs(n - at), e) for n, e in enumerate(steps) if e.id not in self.kept or self.kept[e.id][0] != e.version]
        if not missing:
            self.rest()
            return False
        step = min(missing, key=lambda m: m[0])[1]
        try:
            self.kept[step.id] = (step.version, self._draw(step.id, busy))
        except RenderCancelled:
            pass  # drawn when it is quiet again
        except Exception:
            self.kept[step.id] = (step.version, b"")
            raise
        return True

    def _draw(self, step_id: int, busy: Callable[[], bool]) -> bytes:
        def check() -> None:
            if busy():
                raise RenderCancelled()

        s = self.session
        if self._images is None or self._images.store is not s.ctx.assets:  # another project has its own
            self.rest()
            self._images = _Images(s.ctx.assets)
        self._images.check = check
        doc = s.step_doc(step_id)
        canvas = doc.canvas
        scale = min(BOX[0] / canvas.width_px, BOX[1] / canvas.height_px)
        region = canvas_region(canvas, max(1, round(canvas.width_px * scale)), max(1, round(canvas.height_px * scale)))
        nets = _Nets(s, step_id, check, self._built)
        ctx = RenderContext(s.device, self._images, nets, CHUNK_PX, find_layer=layer_finder(doc.layers))
        try:
            with torch.no_grad():
                rgba = composite_region(doc, region, ctx)
                if canvas.background:
                    rgba = flatten(rgba, canvas.background)
                pixels = (rgba.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        finally:
            for layer_id in nets.lent:
                s.ctx.nets.get(s.find_layer(layer_id))  # its own settings back
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="WEBP", quality=85, method=2)
        return buf.getvalue()
