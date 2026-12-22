"""Merging layers into one layer of pixels, mixed into the Session (app/session.py).

    {"op": "merge_layers", "ids": [...]}    these layers; one id merges that layer into the one below it
    {"op": "merge_visible"}                 every layer of the artwork that shows
    {"op": "stamp_visible", "id": id}       the same as a new layer on top, keeping the originals

The result is drawn at the canvas's full resolution with effects, masks, opacity, clipping and the
blending among the merged layers baked in. It lies where the topmost of them was, at 100% opacity, and
takes the id of the bottom one; what read any of them reads it. It is on Normal, or on the bottom one's
blend mode when only that keeps the picture. It has the topmost one's name, or the lower one's when one
layer is merged down, as in Photoshop. A group merges as one layer, alone too: one that was a picture of
its own keeps its blend mode, and hidden layers in it go.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
from collections.abc import Callable

import numpy as np
import torch

from ..composite.compositor import composite_region, groups
from ..document.groups import Order, blend_of, clip_units, in_target, is_group, is_isolated
from ..document.model import Document, ImageLayer, Layer, new_id
from ..net.coords import canvas_region, iter_tiles
from ..render.layer import PICTURE_PX, of_doc

MERGES = ("merge_layers", "merge_visible")
TILE = 1024
# The picture has changed when more than CHANGED_PIXELS pixels of a copy PICTURE_PX long are off by more
# than CHANGED_LEVELS of 255: 8-bit rounding, and what a blend mode above makes of it, stays under that.
CHANGED_LEVELS, CHANGED_PIXELS = 4.5, 3

BLENDED = "merged layers were blending with layers below them"
BETWEEN = "layers between the merged ones are now below them"
READ = "other layers read a merged layer, or are clipped to one"
STAMPED = "Stamped. The picture changed: see-through parts now show twice."


def showing(layers: list[Layer], with_groups: bool = False) -> dict[str, bool]:
    """The layers that show, bottom first: id -> whether it is part of the target rather than of the artwork.
    What is clipped to a hidden layer is hidden too, and belongs where that layer does; what is in a hidden
    group is hidden, and in a group of the target part of it. `with_groups`: the groups that show something too."""
    order, out = Order(layers), {}

    def look(group: str, aimed: bool) -> None:
        for base, clipped in clip_units(order.kids[group]):
            if not base.visible:
                continue
            for l in (base, *clipped):
                target = aimed or base.target
                if not l.visible:
                    continue
                if not is_group(l):
                    out[l.id] = target
                    continue
                look(l.id, target)
                inside = {out[m.id] for m in order.flat(l.id) if m.id in out}
                if with_groups and inside:
                    out[l.id] = target if target in inside else True

    look("", False)
    return out


def picked(layers: list[Layer], ids) -> list[str]:
    """The layers that merging `ids` takes, bottom first; a group stands for all it holds. Hidden ones stay
    as they are, and so do targets picked along with layers of the artwork. Raises ValueError, saying why,
    when there is nothing to merge."""
    order = Order(layers)
    if not isinstance(ids, (list, tuple)) or not ids:
        raise ValueError("no layers to merge")
    for i in ids:
        if i not in order.by_id:
            raise ValueError(f"no layer with id {i!r}")
    shown = showing(layers, with_groups=True)
    roots = [l.id for l in order.roots(ids)]
    if len(roots) == 1 and is_group(order.by_id[roots[0]]):
        if roots[0] not in shown:
            raise ValueError("this group is hidden, or holds nothing that shows")
        return roots
    if len(roots) == 1:
        siblings = [l.id for l in order.kids[order.by_id[roots[0]].group]]
        at = siblings.index(roots[0])
        if at == 0:
            raise ValueError("there is no layer below this one to merge it into")
        pair = siblings[at - 1 : at + 1]
        if any(i not in shown for i in pair):
            raise ValueError("this layer, or the one below it, is hidden")
        if shown[pair[0]] != shown[pair[1]]:
            raise ValueError("a target does not merge with a layer of the artwork")
        return pair
    found = [i for i in roots if i in shown]
    if not all(shown[i] for i in found):
        found = [i for i in found if not shown[i]]
    if len(found) < 2 and not (found and is_group(order.by_id[found[0]])):
        raise ValueError("fewer than two of these layers show")
    return found


def merged_by(layers: list[Layer], cmd: dict) -> list[str]:
    """The layers a command merges away, bottom first; none for any other command."""
    if cmd["op"] == "merge_layers":
        return picked(layers, cmd.get("ids"))
    if cmd["op"] == "merge_visible":
        found = [i for i, target in showing(layers).items() if not target]
        if len(found) < 2:
            raise ValueError("fewer than two layers show")
        return found
    return []


def stacked(layers: list[Layer], ids: list[str], result: Layer, target: bool, beside: bool = False) -> tuple[list[Layer], set[str]]:
    """The layers once `result` has taken the place of `ids`, and the ids of all that went. It goes in the
    group it names, where the topmost was: above what else is clipped to that one's base, or, `beside`, among
    those. What is still clipped to a merged base goes right above it. A merged group goes with all it holds;
    but layers of the target stay, below the result, when what is merged is not (`target`). A group left with
    nothing goes too."""
    group = result.group
    order = Order(copy.copy(l) for l in layers)
    merged = [order.by_id[i] for i in ids]
    top = merged[-1]
    while top.group != group:
        top = order.by_id[top.group]
    after = top if beside else next((base, *clipped)[-1] for base, clipped in clip_units(order.kids[group]) if any(l is top for l in (base, *clipped)))

    gone = {l.id for m in merged for l in order.block(m)}
    aims = [] if target else [l for m in merged for l in order.flat(m.id) if l.target and not any(g.target for g in order.above(l))]
    gone -= {l.id for a in aims for l in order.block(a)}
    around = {group, *(g.id for g in order.above(order.by_id[group]))} if group else {""}
    for l in order.flat():  # the inner ones of nested groups come first
        inside = order.kids.get(l.id)
        if inside and l.id not in gone and l.id not in around and all(m.id in gone for m in inside):
            gone.add(l.id)
            merged.append(l)
    taken = [l for l in merged if not any(g.id in gone for g in order.above(l))]
    at, orphans = order.clear_out(taken, group, after)
    for a in aims:
        order.take(a)
        a.clip = False
    order.put([*aims, result, *orphans], group, at)
    return order.flat(), gone


def _bytes(rgba: torch.Tensor) -> np.ndarray:
    return (rgba.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


def _premultiplied(rgba: torch.Tensor) -> torch.Tensor:
    return torch.cat([rgba[..., :3] * rgba[..., 3:], rgba[..., 3:]], dim=-1)


def _differ(a: torch.Tensor, b: torch.Tensor) -> bool:
    return int(((a - b).abs().amax(dim=-1) > CHANGED_LEVELS / 255).sum()) > CHANGED_PIXELS


# One way to put a merged layer in: the layer, still without its pixels; the layers with it among them; and
# what draws it over a region.
Way = tuple[ImageLayer, list[Layer], Callable]


def _on(way: Way, blend: str) -> Way:
    """The same way, the merged layer on another blend mode."""
    result = dataclasses.replace(way[0], blend=blend)
    return result, [result if l is way[0] else l for l in way[1]], way[2]


def _out_of_memory(e: BaseException) -> bool:
    """Whether `e` says that memory ran out: PyTorch's own allocator, and some drivers, only say so in words."""
    return isinstance(e, (MemoryError, torch.OutOfMemoryError)) or (isinstance(e, RuntimeError) and "memory" in str(e).lower())


def _or_says_why(op):
    """A merge that runs out of memory, wherever it does, leaves that as its only note."""

    @functools.wraps(op)
    def run(self, doc, cmd):
        from .session import CommandError

        said = len(self.notes)
        try:
            return op(self, doc, cmd)
        except Exception as e:
            if not _out_of_memory(e):
                raise
            self.notes[said:] = ["Not merged: this canvas needs more memory than there is."]
            raise CommandError(f"out of memory: {e}") from e

    return run


class MergeOps:
    # Called with (done, total) between the tiles of a merge: the server lets waiting pictures be drawn
    # and says how far it has got.
    on_merge: Callable[[int, int], None] | None = None

    def _merging(self, cmd: dict) -> list[str]:
        """The layers `cmd` merges away. Raises CommandError when it cannot."""
        from .session import CommandError

        try:
            return merged_by(self.doc.layers, cmd)
        except ValueError as e:
            raise CommandError(str(e)) from None

    def _merged_away(self, cmd: dict) -> set[str]:
        """Every layer that `cmd` merges away, those in groups too."""
        order = Order(self.doc.layers)
        return {l.id for i in self._merging(cmd) for l in order.block(order.by_id[i])}

    @_or_says_why
    def _op_merge_layers(self, doc, cmd):
        from .session import _find

        ids = self._merging(cmd)
        name = _find(self.doc, ids[0] if len(set(cmd["ids"])) == 1 else ids[-1]).name
        return self._merge(doc, ids, name, "Merge layers")

    @_or_says_why
    def _op_merge_visible(self, doc, cmd):
        return self._merge(doc, self._merging(cmd), "Merged", "Merge visible", group="")

    @_or_says_why
    def _op_stamp_visible(self, doc, cmd):
        from .session import CommandError

        if all(showing(doc.layers).values()):
            raise CommandError("no layer shows")
        stamp = ImageLayer(id=new_id(), name="Stamp", asset="", kind="pixels")
        self._own_id(doc, stamp, cmd)
        doc.layers.append(stamp)
        draw = lambda region, ctx: composite_region(self.doc, region, ctx)  # noqa: E731
        if self._keeping([(stamp, doc.layers, draw)]) is None:
            self.notes.append(STAMPED)
        stamp.asset = self._flattened(draw)
        return "Stamp visible", stamp.id, {}

    def _merge(self, doc, ids: list[str], name: str, label: str, group: str | None = None):
        """Put one layer in the place of `ids`. The merged layers are drawn from the document as it was
        (self.doc): in `doc` what read them reads the result. `group`: where it goes, if not in the topmost one's."""
        from .session import _read_copies

        was, shown = self.doc.layers, showing(self.doc.layers, with_groups=True)
        order = Order(was)
        taken = [l for l in was if l.id in ids]
        target = shown[ids[0]]
        inside = {l.id for t in taken for l in order.block(t)}
        # The result goes in the topmost one's group, whose look it then takes on: that is not baked in, nor is
        # that of the groups around it. The looks of other groups the layers were in are.
        group = taken[-1].group if group is None else group
        around = [g.id for g in ([order.by_id[group], *order.above(order.by_id[group])] if group else [])]
        scope = next((g for g in around if inside <= {l.id for l in order.flat(g)}), "")
        bare = around[: around.index(scope)] if scope else around

        blend = blend_of(taken[0]) if len(taken) == 1 and is_isolated(order, taken[0]) else "normal"  # a group by itself
        result = ImageLayer(id=ids[0], name=name, asset="", kind="pixels", blend=blend, target=target and not (group and in_target(order, order.by_id[group])), group=group)
        cut = lambda region, ctx: composite_region(self.doc, region, ctx, target=target, only=set(ids), within=scope, bare=bare)  # noqa: E731
        layers, gone = stacked(doc.layers, ids, result, target)
        ways = [(result, layers, cut)]
        clipped = next(clipped for base, clipped in groups(was) if any(l is taken[0] for l in (base, *clipped)))
        if all(any(l is c for c in clipped) for l in taken):
            # All are clipped to one layer that stays: so is the result, if it looks the same that way. If it
            # does not (a soft edge under several layers) it is cut to that layer's shape instead, unless
            # others clipped to it lie above.
            held = dataclasses.replace(result, clip=True)
            alone = Document(doc.canvas, [dataclasses.replace(l, clip=False, target=target, blend=blend_of(l)) if l.id in ids else l for l in was])
            uncut = lambda region, ctx: composite_region(alone, region, ctx, target=target, only=set(ids), within=scope)  # noqa: E731
            swapped, _ = stacked(doc.layers, ids, held, target, beside=True)
            ways = [(held, swapped, uncut), *(ways if clipped[-1].id == ids[-1] else [])]
        for _, layers, _ in ways:
            _read_copies(layers, dict.fromkeys(gone, ids[0]))

        if blend_of(taken[0]) != blend:  # what blended with the layers below may still do so as one layer
            ways = [w for way in ways for w in (way, _on(way, blend_of(taken[0])))]
        way = self._keeping(ways)
        if way is None:
            way = ways[0]
            among = [n for n, l in enumerate(was) if l.id in inside]
            blending = any(blend_of(l) != "normal" for l in was if l.id in inside and not (len(taken) == 1 and blend != "normal"))
            between = any(l.id in shown and not is_group(l) and l.id not in inside for l in was[among[0] : among[-1]])
            why = BLENDED if blending else BETWEEN if between else READ
            self.notes.append(f"Merged. The picture changed: {why}.")
        result, doc.layers, draw = way
        result.asset = self._flattened(draw)
        return label, result.id, {}

    def _keeping(self, ways: list[Way]) -> Way | None:
        """The first of these ways that keeps the picture: the document composited before and after, small.
        Both are drawn alike but for the result, which is drawn as small and lies on the same pixels, so
        nothing else tells them apart."""
        canvas, assets = self.doc.canvas, self.ctx.assets
        k = PICTURE_PX / max(canvas.width_px, canvas.height_px)  # the size at which image inputs read a layer, too
        region = canvas_region(canvas, max(1, round(canvas.width_px * k)), max(1, round(canvas.height_px * k)))
        known, drawn = set(assets.ids()), {}
        with torch.no_grad():
            try:
                before = {t: _premultiplied(composite_region(self.doc, region, self.ctx, target=t)) for t in {l.target for l in self.doc.layers}}
                for way in ways:
                    result, layers, draw = way
                    if draw not in drawn:
                        drawn[draw] = assets.add_array(_bytes(draw(region, self.ctx)))
                    # held to the canvas's box: rounded to whole pixels, its own shape may be a little off the canvas's
                    small = dataclasses.replace(result, asset=drawn[draw], frame=[region.x0, region.y0, region.x1, region.y1])
                    after = Document(canvas, [small if l is result else l for l in layers])
                    ctx = of_doc(self.ctx, after)
                    if not any(_differ(was, _premultiplied(composite_region(after, region, ctx, target=t))) for t, was in before.items()):
                        return way
            finally:
                for asset in set(drawn.values()) - known:
                    assets.remove(asset)
        return None

    def _flattened(self, draw) -> str:
        """What `draw` draws over the canvas at its full resolution, tile by tile, as an image."""
        canvas = self.doc.canvas
        ctx = dataclasses.replace(self.ctx, effect_cache={})  # as an export: effects that read far are worked out once
        tiles = list(iter_tiles(canvas_region(canvas), TILE))
        pixels = np.empty((canvas.height_px, canvas.width_px, 4), np.uint8)
        with torch.no_grad():
            for n, (x, y, region) in enumerate(tiles):
                if n and self.on_merge is not None:
                    self.on_merge(n, len(tiles))
                pixels[y : y + region.height, x : x + region.width] = _bytes(draw(region, ctx))
        return self.ctx.assets.add_array(pixels)
