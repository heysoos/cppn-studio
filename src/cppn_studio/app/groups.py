"""Groups of layers, mixed into the Session (app/session.py). document/groups.py has the order and the maths.

    {"op": "group", "ids": [...], "name": ..., "id": ...}    these layers into a new group, at the topmost one's place
    {"op": "ungroup", "id": id}                              what a group holds, in its place
    {"op": "move_layers", "ids": [...], "above": id}         to a place in the order, in and out of groups
    {"op": "place_layers", "layers": {id: transform}, "masks": {id: transform}}
                                                             placements worked out by the canvas: what a drag sends
    {"op": "transform_layers", "ids": [...], "move": [dx, dy], "rotate": r, "scale": k, "about": [x, y]}
                                                             the same, worked out here
    {"op": "fold_group", "id": id, "folded": true}           how the Layers panel shows it: no undo step
"""

from __future__ import annotations

import math

import torch

from ..assets.sample import raster_frame
from ..composite.compositor import composite_region
from ..document import groups as g
from ..document.model import Document, GroupLayer, ImageLayer, Layer, TextLayer, new_id
from ..net.coords import canvas_region, place_affine
from ..render.layer import PICTURE_PX, of_doc
from .merge import _differ, _premultiplied

UNGROUPED = "Ungrouped. The picture changed: the group's own look is gone."


def _numbers(value, count: int, what: str) -> list[float]:
    from .session import CommandError

    ok = isinstance(value, (list, tuple)) and len(value) == count and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)
    if not ok:
        raise CommandError(f"{what} must be {count} numbers")
    return [float(v) for v in value]


class GroupOps:
    def _roots(self, doc, cmd) -> list[Layer]:
        """The layers `ids` names, bottom first, a group standing for all it holds."""
        from .session import CommandError, _find

        ids = cmd.get("ids")
        if not isinstance(ids, (list, tuple)):
            raise CommandError("ids must be a list of layers")
        for i in ids:
            _find(doc, i)
        return g.Order(doc.layers).roots(ids)

    @staticmethod
    def _slot_of(cmd) -> dict:
        """Where a command puts layers: above or below one, or on top in a group."""
        return {key: cmd.get(key) or None for key in ("above", "below")} | {"group": cmd.get("group")}

    def _op_group(self, doc, cmd):
        """Layers into a new group at the topmost one's place, in the group that one is in. With no ids, an
        empty group at `above`, `below` or on top in `group`."""
        order, picked = g.Order(doc.layers), self._roots(doc, cmd)
        name = cmd.get("name") or f"Group {sum(map(g.is_group, doc.layers)) + 1}"
        made = GroupLayer(id=new_id(), name=str(name))
        self._own_id(doc, made, cmd)
        if not picked:
            g.insert(doc, [made], **self._slot_of(cmd))
            return "New group", made.id, {}
        ids = {l.id for l in picked}
        top = order.by_id[picked[-1].id]
        parent = top.group
        base, clipped = next(unit for unit in g.clip_units(order.kids[parent]) if any(l is top for l in (*unit[1], unit[0])))
        # Layers that are all clipped to one that stays out: the group is clipped to it in their place.
        made.clip = all(l.id in {c.id for c in clipped} for l in picked) and base.id not in ids
        bases = {c.id: b.id for b, over in order.units() for c in over}
        at, orphans = order.clear_out(picked, parent, top if made.clip else (base, *clipped)[-1])
        for l in picked:
            if bases.get(l.id, l.id) not in ids:  # what it was clipped to is not in the group: it would be clipped to another
                l.clip = False
        order.put([made, *orphans], parent, at)
        order.put(picked, made.id)
        doc.layers = order.flat()
        return "Group layers", made.id, {}

    def _op_ungroup(self, doc, cmd):
        """What a group holds goes in its place, and its own opacity, blend mode, mask and effects go. What it
        held stays hidden, in the target or clipped when the group was."""
        from .session import CommandError, _find

        group = _find(doc, cmd["id"])
        if not g.is_group(group):
            raise CommandError(f"layer {group.name!r} is not a group")
        order = g.Order(doc.layers)
        inside, siblings = order.kids[group.id], order.kids[group.group]
        at = g.position(siblings, group)
        clipped = group.clip and at > 0
        plain = group.opacity >= 1 and group.mask is None and not clipped and not g.is_isolated(order, group)
        for n, l in enumerate(inside):
            l.clip = clipped or (l.clip and n > 0)
            l.target = l.target or group.target
            l.visible = l.visible and group.visible
        order.take(group)
        order.put(inside, group.group, at)
        doc.layers = order.flat()
        read = any(group.id in g.reads(l) for l in doc.layers)
        if (not plain or read) and self._looks_change(doc):
            self.notes.append(UNGROUPED)
        return "Ungroup layers", None, {}

    def _looks_change(self, doc: Document) -> bool:
        """Whether the picture, or the target, of `doc` differs from the document's as it is: both composited
        small. Not for commands that change a network's weights."""
        canvas = doc.canvas
        k = PICTURE_PX / max(canvas.width_px, canvas.height_px)
        region = canvas_region(canvas, max(1, round(canvas.width_px * k)), max(1, round(canvas.height_px * k)))
        ctx = of_doc(self.ctx, doc)
        with torch.no_grad():
            for target in {l.target for l in self.doc.layers}:
                before = _premultiplied(composite_region(self.doc, region, self.ctx, target=target))
                after = _premultiplied(composite_region(doc, region, ctx, target=target))
                if _differ(before, after):
                    return True
        return False

    def _op_move_layers(self, doc, cmd):
        """Layers, keeping their order, right above or below another, in the group that one is in; or on top
        in `group` ("": out of every group)."""
        from .session import CommandError

        moved = self._roots(doc, cmd)
        if not moved:
            raise CommandError("no layers to move")
        g.move(doc, [l.id for l in moved], **self._slot_of(cmd))
        return "Reorder layers", None, {}

    def _op_place_layers(self, doc, cmd):
        """Set the placements of several layers and groups, and of groups' masks, as one edit: the numbers the
        canvas worked out and has drawn already, so what is kept is what was shown. A group's places its effects
        only: what it holds is placed by its own."""
        from .session import CommandError, _find, _merge

        layers, masks = cmd.get("layers") or {}, cmd.get("masks") or {}
        if not layers and not masks:
            raise CommandError("no layers to place")
        for i, transform in layers.items():
            layer = _find(doc, i)
            _merge(layer.transform, transform)
        for i, transform in masks.items():
            layer = _find(doc, i)
            if layer.mask is None:
                raise CommandError(f"layer {layer.name!r} has no mask")
            _merge(layer.mask.transform, transform)
        return self._placed_label(doc, cmd.get("ids") or [*layers, *masks]), None, {}

    def _placed_label(self, doc, ids) -> str:
        roots = self._roots(doc, {"ids": ids})
        if len(roots) == 1:
            return "Transform group" if g.is_group(roots[0]) else "Transform layer"
        return "Transform layers"

    def _op_transform_layers(self, doc, cmd):
        """Scale layers and all that groups hold along the canvas's axes, turn them, then move them, as one thing."""
        from .session import CommandError

        roots = self._roots(doc, cmd)
        layers, masked = g.moved_with(doc.layers, [l.id for l in roots])
        if not layers:
            raise CommandError("no layers to transform")
        if not any(key in cmd for key in ("move", "rotate", "scale")):
            raise CommandError("give a move, a turn (rotate) or a scale")
        scale = cmd.get("scale", 1.0)
        scale = _numbers(scale if isinstance(scale, (list, tuple)) else [scale, scale], 2, "scale")
        if 0.0 in scale:
            raise CommandError("scale must be other than 0 (negative flips)")
        rotate, move = _numbers([cmd.get("rotate", 0.0)], 1, "rotate")[0], _numbers(cmd.get("move", [0.0, 0.0]), 2, "move")
        about = _numbers(cmd["about"], 2, "about") if cmd.get("about") is not None else self._centre(doc, layers)
        for l in layers:
            l.transform = g.placed(l.transform, about, scale, rotate, move)
        for l in masked:
            l.mask.transform = g.placed(l.mask.transform, about, scale, rotate, move)
        return self._placed_label(doc, [l.id for l in roots]), None, {}

    def _centre(self, doc, layers: list[Layer]) -> tuple[float, float]:
        """The centre of the box around what these layers cover, in document coordinates."""
        xs, ys = [], []
        for l in layers:
            box = None if g.is_group(l) else self._extent(doc, l)
            if box is None:
                continue
            a, b, c, d, e, f = place_affine(l.transform)
            for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])):
                xs.append(a * x + c * y + e)
                ys.append(b * x + d * y + f)
        return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2) if xs else (0.0, 0.0)

    def _extent(self, doc, layer: Layer) -> tuple[float, float, float, float] | None:
        """The box a layer covers in its own space, as the canvas frames it: what it holds (_held), as far as a
        mask that moves with it shows any. The twin of boxFor in frontend/src/components/CanvasView.tsx."""
        box, mask = self._held(doc, layer), layer.mask
        if box is None or mask is None or mask.layer or not mask.linked:
            return box
        assets = self.ctx.assets
        content = assets.mask_box(mask.asset, mask.channel, mask.invert)
        on = content and g.mask_extent(raster_frame(*assets.size(mask.asset), doc.canvas.width_px / doc.canvas.height_px), content, mask)
        if not on:
            return box
        x0, y0, x1, y1 = max(box[0], on[0]), max(box[1], on[1]), min(box[2], on[2]), min(box[3], on[3])
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else box

    def _held(self, doc, layer: Layer) -> tuple[float, float, float, float] | None:
        """The box of what a layer holds, in its own space: the canvas, an image's pixels that are not clear, or
        type. None when there is nothing."""
        canvas = doc.canvas
        aspect = canvas.width_px / canvas.height_px
        if isinstance(layer, ImageLayer):
            content = self.ctx.assets.content_box(layer.asset)
            if content is None:
                return None
            x0, y0, x1, y1 = raster_frame(*self.ctx.assets.size(layer.asset), aspect, layer.frame)
            u0, v0, u1, v1 = content
            return x0 + u0 * (x1 - x0), y0 + v0 * (y1 - y0), x0 + u1 * (x1 - x0), y0 + v1 * (y1 - y0)
        if isinstance(layer, TextLayer):
            from ..text.fonts import default_index
            from ..text.layout import layout_layer
            from ..text.metrics import font_metrics

            face, _ = default_index().resolve(layer.font, layer.style)
            if face is None or not layer.text:
                return None
            unit = canvas.height_px / 2.0
            return tuple(v / unit for v in layout_layer(layer, font_metrics(face), canvas.dpi).bounds)
        return -aspect, -1.0, aspect, 1.0

    def _op_fold_group(self, doc, cmd) -> None:
        """Fold or unfold a group in the Layers panel. Saved with the project; not an edit: undo leaves it be, so
        Session.apply hands it the document itself."""
        from .session import CommandError, _find

        group = _find(doc, cmd["id"])
        if not g.is_group(group) or not isinstance(cmd.get("folded"), bool):
            raise CommandError("folding needs a group, and folded true or false")
        group.folded = cmd["folded"]

    def _holds(self, layer_id, inside_id: str) -> bool:
        """Whether a layer is another, or a group that holds it."""
        order = g.Order(self.doc.layers)
        layer = order.by_id.get(layer_id)
        return layer is not None and any(l.id == inside_id for l in order.block(layer))

    def _group_key(self, group: GroupLayer, depth: int) -> str:
        """Changes exactly when what a group holds would look different, before its own effects and mask."""
        from .session import _digest, _effects_key, _shape

        order = g.Order(self.doc.layers)
        rows = []
        for l in order.flat(group.id):
            row = [l.id, l.group, l.clip, l.target]
            if l.visible and l.opacity > 0:
                row += [l.opacity, l.blend, _effects_key(l), self.mask_key(l, depth), l.mask is not None and l.mask.invert]
                row.append(None if g.is_group(l) else self.state_key(l, depth))
            rows.append(row)
        return _digest(["group", rows, g.in_target(order, group), _shape(self.doc.canvas)])
