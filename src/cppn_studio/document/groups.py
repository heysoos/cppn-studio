"""Groups of layers: the order of the document's list, and what a group holds. No torch.

The list is flat, bottom first. A group is a layer (GroupLayer) whose members lie directly below it in
one unbroken run, each with `group` set to its id. Whatever changes the order goes through Order, which
reads the list as a tree and writes it back from the tree, so a run cannot come out broken.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Iterator

from .model import PASS_THROUGH, GroupLayer, Layer, Mask, Transform

MAX_NESTING = 10  # groups in groups


class OrderError(ValueError):
    """A place in the list that is not there."""


def is_group(layer) -> bool:
    return isinstance(layer, GroupLayer)


def any_groups(layers: Iterable[Layer]) -> bool:
    return any(isinstance(l, GroupLayer) for l in layers)


def clip_units(siblings: list[Layer]) -> Iterator[tuple[Layer, list[Layer]]]:
    """Each base with the layers above it that are clipped to it, bottom first. `siblings`: layers of one group."""
    i = 0
    while i < len(siblings):
        j = i + 1
        while j < len(siblings) and siblings[j].clip:
            j += 1
        yield siblings[i], siblings[i + 1 : j]  # a clipped layer with nothing below it is its own base
        i = j


def position(layers: list[Layer], layer: Layer) -> int:
    return next(n for n, l in enumerate(layers) if l is layer)  # by identity: comparing layers compares all they hold


class Order:
    """The layers as a tree: `kids` holds each group's own members (and, under "", the top level), bottom first."""

    def __init__(self, layers: Iterable[Layer]):
        self.kids: dict[str, list[Layer]] = {"": []}
        self.by_id: dict[str, Layer] = {}
        for l in layers:
            self.kids.setdefault(l.group, []).append(l)
            self.by_id[l.id] = l
            if isinstance(l, GroupLayer):
                self.kids.setdefault(l.id, [])

    def flat(self, group: str = "") -> list[Layer]:
        """The layers in a group, those of the groups in it too, as they lie in the document's list."""
        out: list[Layer] = []
        for l in self.kids.get(group, ()):
            if isinstance(l, GroupLayer):
                out += self.flat(l.id)
            out.append(l)
        return out

    def block(self, layer: Layer) -> list[Layer]:
        """A layer and, for a group, everything in it: what moves, is copied and is deleted together."""
        return [*self.flat(layer.id), layer] if isinstance(layer, GroupLayer) else [layer]

    def above(self, layer: Layer) -> list[Layer]:
        """The groups a layer is in, innermost first."""
        out = []
        while layer.group:
            layer = self.by_id[layer.group]
            out.append(layer)
        return out

    def units(self) -> Iterator[tuple[Layer, list[Layer]]]:
        """The clipping units (clip_units) of the top level and of every group."""
        for siblings in self.kids.values():
            yield from clip_units(siblings)

    def roots(self, ids: Iterable[str]) -> list[Layer]:
        """The layers named, bottom first, without those that lie in a group that is named too."""
        ids = set(ids)
        return [l for l in self.flat() if l.id in ids and not any(g.id in ids for g in self.above(l))]

    def take(self, layer: Layer) -> None:
        """Take a layer out of its place; what a group holds stays in it."""
        self.kids[layer.group] = [l for l in self.kids[layer.group] if l is not layer]

    def put(self, layers: list[Layer], group: str = "", at: int | None = None) -> None:
        """Put layers (of no place, their members known) in a group, from place `at` among its members; None: on top."""
        siblings = self.kids.setdefault(group, [])
        at = len(siblings) if at is None else at
        for l in layers:
            l.group = group
            self.by_id[l.id] = l
            if isinstance(l, GroupLayer):
                self.kids.setdefault(l.id, [])
        siblings[at:at] = layers


    def clear_out(self, taken: list[Layer], group: str, after: Layer) -> tuple[int, list[Layer]]:
        """Take layers out so that one thing can go in their place: the place among `group`'s members right
        above `after` (one of them), and the layers that were clipped to one taken out, now out of any place too.
        A group that was clipped to one and that `group` is or lies in stays, released: it cannot go beside what is in it."""
        ids = {l.id for l in taken}
        siblings = self.kids[group]
        lower = {l.id for l in siblings[: position(siblings, after) + 1]}
        orphans = [l for base, clipped in self.units() if base.id in ids for l in clipped if l.id not in ids]
        around = {group, *(g.id for g in self.above(self.by_id[group]))} if group else set()
        for l in orphans:
            if l.id in around:
                l.clip = False
        orphans = [l for l in orphans if l.id not in around]
        for l in [*taken, *orphans]:
            self.take(l)
        return sum(1 for l in self.kids[group] if l.id in lower), orphans


def slot(order: Order, above: str | None = None, below: str | None = None, group: str | None = None) -> tuple[str, int | None]:
    """The place right above or below a layer, in the group it is in, or on top in `group`: as (group, at) for Order.put.
    OrderError when there is no such place."""
    beside = above or below
    if above and below:
        raise OrderError("give the layer above or the layer below, not both")
    if group and not isinstance(order.by_id.get(group), GroupLayer):
        raise OrderError(f"no group with id {group!r}")
    if not beside:
        return group or "", None
    layer = order.by_id.get(beside)
    if layer is None:
        raise OrderError(f"no layer with id {beside!r}")
    if group is not None and layer.group != group:
        raise OrderError(f"layer {layer.name!r} is not in that group")
    return layer.group, position(order.kids[layer.group], layer) + (1 if above else 0)


def insert(doc, layers: list[Layer], members: list[Layer] = (), above: str | None = None, below: str | None = None, group: str | None = None) -> None:
    """Add layers to the document at a slot. `members`: what the groups among them hold, bottom first, their `group` set."""
    order = Order(doc.layers)
    where, at = slot(order, above, below, group)
    for m in members:
        order.kids.setdefault(m.group, []).append(m)
        order.by_id[m.id] = m
    order.put(layers, where, at)
    doc.layers = order.flat()


def move(doc, ids: Iterable[str], above: str | None = None, below: str | None = None, group: str | None = None) -> None:
    """Move layers (a group with all in it), keeping their order, to a slot."""
    order = Order(doc.layers)
    moved = order.roots(ids)
    taken = {l.id for m in moved for l in order.block(m)}
    if (above or below or group) in taken or (group or "") in taken:
        raise OrderError("a group cannot be moved into itself, nor layers next to themselves")
    for l in moved:
        order.take(l)
    where, at = slot(order, above, below, group)
    order.put(moved, where, at)
    doc.layers = order.flat()


def move_to(doc, layer: Layer, index: int) -> None:
    """Move a layer (a group with all in it) so that it is at `index` in the list. Where the index leaves a
    choice of group, it stays in the one it is in, or else goes in as few as it can."""
    order = Order(doc.layers)
    block = order.block(layer)
    first = index - len(block) + 1
    if not 0 <= first or index >= len(doc.layers):
        raise OrderError(f"layer position {index} is out of range")
    order.take(layer)
    rest = order.flat()
    # the innermost group around the place, then those outside it as long as nothing of theirs lies lower
    choices = [""]
    if first < len(rest):
        over = rest[first]
        choices = [over.id if isinstance(over, GroupLayer) else over.group]
        while choices[-1] and order.block(order.by_id[choices[-1]])[0] is over:
            choices.append(order.by_id[choices[-1]].group)
    where = layer.group if layer.group in choices else choices[-1]
    before = {id(l) for l in rest[:first]}
    siblings = order.kids[where]
    order.put([layer], where, sum(1 for l in siblings if id(l) in before))
    doc.layers = order.flat()


def remove(doc, layer: Layer) -> list[Layer]:
    """Take a layer (a group with all in it) out of the document; returns what went."""
    gone = Order(doc.layers).block(layer)
    ids = {l.id for l in gone}
    doc.layers = [l for l in doc.layers if l.id not in ids]
    return gone


def is_lowest(doc, layer: Layer) -> bool:
    """Whether a layer is the bottom one of its group, or of the document: it has nothing to be clipped to."""
    return next(l for l in doc.layers if l.group == layer.group) is layer


def check(layers: list[Layer]) -> str | None:
    """What is wrong with the groups of a list of layers; None when nothing is."""
    if not any(l.group or isinstance(l, GroupLayer) for l in layers):
        return None
    order = Order(layers)
    depth: dict[str, int] = {"": 0}
    for l in reversed(layers):  # a group lies above its members
        if not isinstance(l.group, str) or (l.group and not isinstance(order.by_id.get(l.group), GroupLayer)):
            return f"layer {l.name!r}: no group with id {l.group!r}"
        if l.group not in depth:
            return f"layer {l.name!r}: a group's layers must lie directly below it"
        if isinstance(l, GroupLayer):
            depth[l.id] = depth[l.group] + 1
            if depth[l.id] > MAX_NESTING:
                return f"layer {l.name!r}: groups nest at most {MAX_NESTING} deep"
    for l, placed in zip(layers, order.flat()):
        if l is not placed:
            return f"layer {l.name!r}: a group's layers must lie directly below it, in one run"
    return None


# ------------------------------------------------------------------- the look


def isolated(group: GroupLayer, clipped: list[Layer]) -> bool:
    """Whether a group is composited by itself, as one picture, before it blends: on any mode but Pass
    through, with active effects, or with layers clipped to it (`clipped`). One that is clipped itself always is."""
    return group.blend != PASS_THROUGH or bool(clipped) or (group.effects_on and any(e.enabled for e in group.effects))


def is_isolated(order: Order, group: GroupLayer) -> bool:
    """`isolated`, for a group wherever it lies."""
    base, clipped = next(unit for unit in clip_units(order.kids[group.group]) if group in (unit[0], *unit[1]))
    return base is not group or isolated(group, clipped)


def blend_of(layer: Layer) -> str:
    """The mode a layer or an isolated group blends in: Pass through is then Normal."""
    return "normal" if layer.blend == PASS_THROUGH else layer.blend


def marked(order: Order, layer: Layer) -> bool:
    """Whether a layer, or a group it is in, is marked as target."""
    return layer.target or any(g.target for g in order.above(layer))


def in_target(order: Order, layer: Layer) -> bool:
    """Whether a layer is drawn as part of the training target rather than of the picture: what is clipped
    to a layer belongs where that layer does, and all a group holds where the group does."""
    while True:
        siblings = order.kids[layer.group]
        at = position(siblings, layer)
        while at and siblings[at].clip:
            at -= 1
        if siblings[at].target:
            return True
        if not layer.group:
            return False
        layer = order.by_id[layer.group]


def alone(layers: list[Layer], layer: Layer) -> list[Layer]:
    """A layer by itself, shown or not, with all a group holds: the layers of a document of its own."""
    order = Order(layers)
    if not isinstance(layer, GroupLayer):
        return [dataclasses.replace(layer, visible=True, target=False, clip=False, group="")]
    members = order.flat(layer.id)
    if in_target(order, layer):  # all of it is
        members = [dataclasses.replace(l, target=False) for l in members]
    return [*members, dataclasses.replace(layer, visible=True, target=False, clip=False, group="")]


def reads(layer: Layer) -> set[str]:
    """The layers a layer reads through its mask and image inputs (not itself)."""
    out = {layer.mask.layer} if layer.mask is not None else set()
    if layer.kind == "cppn":
        out |= {i.layer for i in layer.net.image_inputs}
    return out - {"", layer.id}


def read_closure(layers: list[Layer], ids: Iterable[str]) -> set[str]:
    """Every layer that the pictures of these depend on: themselves, what groups hold, and what those read."""
    order = Order(layers)
    found: set[str] = set()
    todo = [i for i in ids]
    while todo:
        i = todo.pop()
        if i in found or i not in order.by_id:
            continue
        found.add(i)
        todo += [l.id for l in order.kids.get(i, ())]
        todo += reads(order.by_id[i])
    return found


# ------------------------------------------------------------------ placement


def moved_with(layers: list[Layer], ids: Iterable[str]) -> tuple[list[Layer], list[GroupLayer]]:
    """What moving, turning or scaling these layers together changes: the layers whose `transform` does (the
    groups among them and in them too, for their effects), and the groups whose image mask's does (when
    linked: as a linked mask follows its layer)."""
    order = Order(layers)
    moved = [l for r in order.roots(ids) for l in order.block(r)]
    return moved, [l for l in moved if isinstance(l, GroupLayer) and l.mask is not None and l.mask.linked and not l.mask.layer]


def mask_frame(layer: Layer) -> Transform:
    """What a linked image mask is placed in: its layer. A group's is placed on the canvas, and moved along."""
    return Transform() if isinstance(layer, GroupLayer) else layer.transform


def placed(t: Transform, about: tuple[float, float], scale: tuple[float, float] = (1.0, 1.0), rotate: float = 0.0, move: tuple[float, float] = (0.0, 0.0)) -> Transform:
    """A placement scaled along the canvas's axes and turned about a point, then moved. The twin of
    placeGroup in frontend/src/multi.ts: tests/fixtures/place_group.json holds both to the same numbers.
    A layer at an angle to a stretch is resized evenly by the mean of the two: a placement cannot shear.
    It can be flipped, though: that turns it the other way."""
    (px, py), (fx, fy) = about, scale
    x, y, sx, sy, rotation = t.tx - px, t.ty - py, t.scale_x, t.scale_y, t.rotation
    if fx == fy:
        x, y, sx, sy = x * fx, y * fx, sx * fx, sy * fx
    else:
        x, y = x * fx, y * fy
        turn = t.rotation / (math.pi / 2) % 2
        if abs(turn - round(turn)) >= 1e-6:
            k = math.sqrt(abs(fx * fy))
            sx, sy = sx * math.copysign(k, fx), sy * math.copysign(k, fy)
            rotation = -rotation if fx * fy < 0 else rotation
        elif round(turn) % 2 == 1:
            sx, sy = sx * fy, sy * fx
        else:
            sx, sy = sx * fx, sy * fy
    c, s = math.cos(rotate), math.sin(rotate)
    return Transform(tx=px + c * x - s * y + move[0], ty=py + s * x + c * y + move[1], rotation=rotation + rotate, scale_x=sx, scale_y=sy)


ENDLESS = 1e3  # further than any canvas reaches


def mask_extent(frame: tuple[float, float, float, float], content: tuple[float, float, float, float], mask: Mask) -> tuple[float, float, float, float] | None:
    """The box, in its layer's space, around what a linked image mask shows. `frame`: what its image covers in the
    mask's space; `content`: the part of that which shows, 0 to 1. None when it shows without end. The twin of
    maskExtent in frontend/src/transformBox.ts."""
    if mask.fill <= 0 and mask.invert:
        return None
    x0, y0, x1, y1 = frame
    u0, v0, u1, v1 = content
    on = mask.fill > 0  # what reaches the image's edge goes on past it
    left, right = -ENDLESS if on and u0 <= 0 else x0 + u0 * (x1 - x0), ENDLESS if on and u1 >= 1 else x0 + u1 * (x1 - x0)
    top, bottom = -ENDLESS if on and v0 <= 0 else y0 + v0 * (y1 - y0), ENDLESS if on and v1 >= 1 else y0 + v1 * (y1 - y0)
    t = mask.transform
    c, s = math.cos(t.rotation), math.sin(t.rotation)
    at = [(t.tx + c * t.scale_x * x - s * t.scale_y * y, t.ty + s * t.scale_x * x + c * t.scale_y * y) for x in (left, right) for y in (top, bottom)]
    return min(x for x, _ in at), min(y for _, y in at), max(x for x, _ in at), max(y for _, y in at)
