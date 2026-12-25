"""The editing session: the document, its weights, undo history and project file.

Everything the UI can do to a document goes through `Session.apply`. A command is applied to a
copy of the document, validated, and only then swapped in, so a bad command changes nothing.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import dataclasses
import hashlib
import importlib
import io
import itertools
import json
import math
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..assets.sample import image_extent, raster_frame
from ..assets.store import AssetStore, decode_image
from ..color import parse_hex, parse_hex_alpha
from ..device import limit_memory, release
from ..composite.compositor import composite_region, effected, flatten, layer_rgba, thumbnail
from ..effects.base import check_params, space_on, value_of
from ..document import groups as layer_groups
from ..document.model import (
    Canvas,
    CPPNLayer,
    Document,
    Effect,
    FillLayer,
    GroupLayer,
    ImageInputSpec,
    Layer,
    Mask,
    NetworkSpec,
    Objective,
    TrainSpec,
    Transform,
    new_id,
    ImageLayer,
    is_pixels,
    TextLayer,
)
from ..effects import registry as effect_registry
from ..document.colour import apply_adjust_props
from ..document.serialize import REGULARISERS, DocumentError, doc_from_json, doc_to_json, fold_freeze_readout, referenced_assets, validate
from ..factory import new_cppn_layer, new_image_layer
from ..net.cppn import CPPNNet, NetRegistry, build_network, load_matching, load_overlap, reroll_signature, seeded_z, shape_signature
from ..net import weights as wview
from ..train.losses import falloff_picture
from ..train.sampling import to_document
from ..train.trainer import Trainer, fitted_goals, pointwise, through, trained_effects, trains
from ..net.groups import fill_groups
from ..net.presets import PRESETS
from . import events
from .groups import GroupOps
from .merge import MERGES, MergeOps
from .presets import PresetStore
from .selecting import SelectionOps
from ..project.file import load_project, save_project
from ..net.coords import Region, canvas_region, compose, compose_affine, composes_exactly, invert_affine, inverse, invertible, pixel_size, place_affine, region_grid, subregion, to_layer_space
from ..paint import brush, selection as marquee, tips
from ..render.layer import MAX_MASK_DEPTH, RenderContext, build_inputs, of_doc, render_layer, render_mask, to_rgba
from ..text.ops import TextOps, text_key

UNDO_DEPTH = 200
_NET_FIELDS = {f.name for f in dataclasses.fields(NetworkSpec)} - {"seed"}
_TRAIN_FIELDS = {f.name for f in dataclasses.fields(TrainSpec)}
_RESTARTS_WEIGHTS = {"set_net", "apply_preset", "reseed", "set_weights", "scale_weights", "reset_weights", "remove_layer", "rasterize_layer", "apply_effects", "apply_mask"}
_LAYER_LABELS = {
    "name": "Rename layer",
    "visible": "Show or hide layer",
    "opacity": "Change opacity",
    "blend": "Change blend mode",
    "transform": "Transform layer",
    "adjust": "Adjust colour",
    "target": "Use as target",
    "clip": "Clip to the layer below",
    "effects_on": "Effects on/off",
}


# On/off properties: the undo step says which way it went, as Photoshop's history does.
_ON_OFF_LABELS = {
    "target": ("Make target", "Remove target"),
    "visible": ("Show layer", "Hide layer"),
    "clip": ("Clip to the layer below", "Release clip"),
    "effects_on": ("Effects on", "Effects off"),
}

# A sweep down the eye or target column is one step over several layers: its label says so.
_PLURAL_LABELS = {"Show layer": "Show layers", "Hide layer": "Hide layers", "Make target": "Make targets", "Remove target": "Remove targets"}


def _layer_label(props: dict) -> str:
    key, value = next(iter(props.items()))
    if key in _ON_OFF_LABELS:
        return _ON_OFF_LABELS[key][0 if value else 1]
    return _LAYER_LABELS[key]


# Commands by an earlier name: still understood, no longer documented.
_OLD_OPS = {"add_paint": "add_pixels"}  # before 0.3 a pixel layer was a "paint layer"


class CommandError(ValueError):
    pass


def _digest(payload) -> str:
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _shape(canvas: Canvas | None) -> list | None:
    # images and masks are fitted to the canvas, so its shape is part of how they look
    return [canvas.width_px, canvas.height_px, *(canvas.origin or ()), *(canvas.reach or ())] if canvas is not None else None


def render_key(layer: Layer, weights_version: int, canvas: Canvas | None = None) -> str:
    """Changes exactly when the layer's raster (before effects, mask and opacity) would change."""
    transform = dataclasses.asdict(layer.transform)
    if isinstance(layer, CPPNLayer):
        return _digest(["cppn", dataclasses.asdict(layer.net), layer.z, transform, weights_version, _shape(canvas)])
    if isinstance(layer, FillLayer):
        return _digest(["fill", layer.fill, layer.color, [list(stop) for stop in layer.stops], transform, _shape(canvas)])
    if isinstance(layer, TextLayer):  # sizes are in points, so the dpi is part of how it looks
        return _digest(["text", text_key(layer), transform, _shape(canvas), canvas.dpi if canvas is not None else None])
    return _digest(["image", layer.asset, transform, _shape(canvas)])


def mask_key(layer: Layer, canvas: Canvas | None = None) -> str | None:
    if layer.mask is None:
        return None
    mask = dataclasses.asdict(layer.mask)
    del mask["invert"]  # applied when compositing, so toggling it needs no new raster
    return _digest([mask, dataclasses.asdict(layer_groups.mask_frame(layer)) if layer.mask.linked else None, _shape(canvas)])


def _effects_key(layer: Layer) -> list:
    """The effects that act on the layer, as they would change its picture. A group's come with its placement,
    which is theirs alone; any other layer's is part of its render key."""
    active = [[e.kind, e.params] for e in effect_registry.active_effects(layer)]
    if active and layer.effect_scale != 1.0:
        active.append(layer.effect_scale)
    return [*active, dataclasses.asdict(layer.transform)] if active and isinstance(layer, GroupLayer) else active


def _read_copies(copies: list[Layer], made: dict[str, str]) -> None:
    """Point what copies read of layers copied with them (or of themselves) at the copies: every field
    that holds a layer's id. `made` is original id -> copy id; other layers are read as before."""
    for layer in copies:
        reads = [layer.mask] if layer.mask is not None else []
        if isinstance(layer, CPPNLayer):
            reads += [*layer.net.image_inputs, *(layer.train.objectives if layer.train is not None else [])]
        for r in reads:
            r.layer = made.get(r.layer, r.layer)


@dataclass
class _Copied:
    """A layer as it was when it was copied: nothing done to the document afterwards changes it."""

    layer: Layer
    weights: dict | None  # CPPN layers: the weights, and the kept original if there was one
    original: dict | None
    training: dict | None  # where its training left off
    images: dict[str, Path]  # the image files it uses, to bring along into another project
    marks: dict = field(default_factory=dict)  # its restore points


@dataclass
class _CopiedPixels:
    """Pixels copied from inside a selection, and where on the canvas they were."""

    rgba: np.ndarray  # (h, w, 4) uint8, straight alpha, at the canvas's resolution
    centre: tuple[float, float]  # in document coordinates
    half: tuple[float, float]  # half its width and height in document coordinates
    name: str


_numbers = itertools.count(1)  # names every undo step, and every change to one


@dataclass
class _Entry:
    label: str
    before: str
    after: str
    before_weights: dict = field(default_factory=dict)
    after_weights: dict = field(default_factory=dict)
    gesture: str | None = None
    # layer id -> where its training had left off (None: nowhere) on each side of the step
    before_training: dict = field(default_factory=dict)
    after_training: dict = field(default_factory=dict)
    # layer id -> its restore points (NetRegistry.marks) on each side of the step
    before_marks: dict = field(default_factory=dict)
    after_marks: dict = field(default_factory=dict)
    # layer id -> its kept original, on the side of the step the document is not on
    originals: dict = field(default_factory=dict, kw_only=True)
    # the layers a gesture's commands named, so a sweep over several gets a plural label
    layer_ids: set = field(default_factory=set)
    # while this is the last step: what could be redone before it, for a gesture that ends where it began
    redo: list = field(default_factory=list)
    # for the History panel: what names the step, the command it began with, and the layers it changed (id -> name)
    id: int = field(default_factory=lambda: next(_numbers))
    op: str = ""
    names: dict = field(default_factory=dict)
    selects: bool = False  # it changes the selection: what goes by that waits for an undo of it
    regroups: bool = False  # it changes which layers there are, their order or their groups: so does what goes by those
    # moves on when the step comes to lead somewhere else: a picture of it is then out of date
    version: int = field(default_factory=lambda: next(_numbers))

    def row(self) -> dict:
        """The step as the History panel lists it: `on` is the same for two steps over the same layers."""
        layer = None if not self.names else next(iter(self.names.values())) if len(self.names) == 1 else f"{len(self.names)} layers"
        on = next(iter(self.names)) if len(self.names) == 1 else _digest(sorted(self.names)) if self.names else None
        return {"id": self.id, "label": self.label, "op": self.op, "layer": layer, "on": on, **({"selects": True} if self.selects else {}), **({"regroups": True} if self.regroups else {})}


def _same_picture(a: dict, b: dict) -> bool:
    """Whether two documents (as JSON) are the same, an effect setting at its default being the same
    as one never set. Defaults are looked up only for effects that differ, once all else is equal."""
    if a == b:
        return True
    if len(a["layers"]) != len(b["layers"]) or {**a, "layers": None} != {**b, "layers": None}:
        return False
    differ = []
    for old, new in zip(a["layers"], b["layers"]):
        if old == new:
            continue
        before, after = old.get("effects") or [], new.get("effects") or []
        if len(before) != len(after) or {**old, "effects": None} != {**new, "effects": None}:
            return False
        differ += [(e, f) for e, f in zip(before, after) if e != f]
    for e, f in differ:
        mod = effect_registry.effects().get(e["kind"])
        if mod is None or {**e, "params": None} != {**f, "params": None}:
            return False
        filled = [{**x["params"], **{p.name: list(v) if isinstance(v := value_of(mod.SPEC, x["params"], p), tuple) else v for p in mod.SPEC.params}} for x in (e, f)]
        if filled[0] != filled[1]:
            return False
    return True


def _b64(t: torch.Tensor) -> str:
    return base64.b64encode(t.detach().float().cpu().contiguous().numpy().tobytes()).decode()


def _chain_json(net: CPPNNet) -> list[dict]:
    """A network's chain of matrices (net/weights.py) as the weights view reads it."""
    layers = []
    for parts, bias in wview.chain(net):
        w = wview.matrix(parts)
        layers.append({"rows": w.shape[0], "cols": w.shape[1], "w": _b64(w), "b": None if bias is None else _b64(bias)})
    return layers


def _add_steps(doc_json: str, layer_id: str, steps: int) -> str:
    """A document as JSON with the layer's trained steps counted on by `steps` (a run moved below it)."""
    doc = doc_from_json(doc_json)
    for layer in doc.layers:
        if layer.id == layer_id and isinstance(layer, CPPNLayer):
            layer.trained_steps += steps
    return doc_to_json(doc)


def _same_state(have: dict, other: dict) -> bool:
    return have.keys() == other.keys() and all(have[k].shape == other[k].shape and torch.allclose(have[k], other[k].to(have[k].device), atol=1e-6) for k in have)


def _out_columns(doc: Document) -> dict[str, int]:
    """Each CPPN layer's Out column: the last of its chain."""
    return {layer.id: len(wview.chain_sizes(layer.net)) - 1 for layer in doc.layers if isinstance(layer, CPPNLayer)}


def _fit_rates(doc: Document, outs: dict[str, int] | None = None) -> None:
    """Drop the learning rates (TrainSpec.rates) a changed network no longer has a place for. A whole
    Out column's rate (the colour layer kept fixed) follows the Out column when layers come or go:
    `outs` is each layer's Out column before the change."""
    for layer in doc.layers:
        if not isinstance(layer, CPPNLayer) or layer.train is None or not layer.train.rates:
            continue
        sizes = wview.chain_sizes(layer.net)
        was, out = (outs or {}).get(layer.id), len(sizes) - 1
        if was is not None and was != out:
            whole = lambda r, c: isinstance(r, dict) and (r.get("column"), r.get("neuron"), r.get("input")) == (c, None, None)  # noqa: E731
            moved = [{**r, "column": out} for r in layer.train.rates if whole(r, was)]
            if moved:
                layer.train.rates = [r for r in layer.train.rates if not whole(r, was) and not whole(r, out)] + moved

        def fits(r) -> bool:
            if not isinstance(r, dict) or not isinstance(r.get("column"), int) or not 1 <= r["column"] < len(sizes):
                return isinstance(r, dict) and not isinstance(r.get("column"), int)  # a malformed entry is left for validate
            n, i = r.get("neuron"), r.get("input")
            return (not isinstance(n, int) or n < sizes[r["column"]]) and (not isinstance(i, int) or i < sizes[r["column"] - 1])

        layer.train.rates = [r for r in layer.train.rates if fits(r)]


def _find(doc: Document, layer_id) -> Layer:
    for layer in doc.layers:
        if layer.id == layer_id:
            return layer
    raise CommandError(f"no layer with id {layer_id!r}")


def _similar(*transforms: Transform) -> bool:
    """Whether a chain of placements (outermost first) only moves, turns and resizes evenly: a
    round brush stays round through it."""
    m = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    for t in transforms:
        m = compose_affine(m, place_affine(t))
    a, b, c, d = m[:4]
    size = abs(a * d - b * c)
    return abs(a * a + b * b - c * c - d * d) <= 1e-9 * max(size, 1e-300) * 2 and abs(a * c + b * d) <= 1e-9 * max(size, 1e-300)


def _square_pixels(frame, w: int, h: int) -> bool:
    """Whether the pixels of a `w` x `h` raster over the box `frame` are square, but for the rounding
    of a raster made coarser to a whole number of pixels."""
    x0, y0, x1, y1 = frame
    return math.isclose((x1 - x0) / w, (y1 - y0) / h, rel_tol=2e-3)


def _shows_turn(tip, place) -> bool:
    """Whether a stroke of `tip` stamped in the axes of a raster that the affine `place` turns or flips
    would differ from the one the canvas showed. Chalk's grain, spatter's drops and scattered dabs are
    random patterns laid out along the canvas's axes; any other tip has only an angle, which is turned."""
    if tip is None or not (tip.shape in ("chalk", "spatter") or tip.scatter > 0):
        return False
    a, b, c, d = place[:4]
    return a <= 0 or d <= 0 or abs(b) > 1e-9 * a or abs(c) > 1e-9 * d


def _placed(transforms) -> list[float]:
    """The affine that places a raster under a chain of placements (outermost first) on the canvas."""
    m = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    for t in transforms:
        m = compose_affine(m, place_affine(t))
    return m


def _merge(obj, props: dict) -> None:
    for key, value in props.items():
        if not hasattr(obj, key):
            raise CommandError(f"unknown property {key!r}")
        setattr(obj, key, value)


def _training_grid(resolution: int, aspect: float) -> tuple[int, int]:
    """The even training grid's width and height, as the trainer lays it out."""
    return (resolution, max(8, round(resolution / aspect))) if aspect >= 1 else (max(8, round(resolution * aspect)), resolution)


def _gradient_stops(stops) -> list[tuple[float, str]]:
    """[[position 0..1, colour], ...] -> sorted stops, '#rgb' widened and every colour lower case."""
    out = []
    for stop in stops:
        if not isinstance(stop, (list, tuple)) or len(stop) != 2:
            raise CommandError(f"a gradient stop is [position, colour], got {stop!r}")
        pos, colour = stop
        if isinstance(pos, bool) or not isinstance(pos, (int, float)) or not 0 <= pos <= 1:
            raise CommandError(f"a gradient position is a number from 0 to 1, got {pos!r}")
        if isinstance(colour, str) and re.fullmatch(r"#[0-9a-fA-F]{3}", colour):
            colour = "#" + "".join(c * 2 for c in colour[1:])
        if not isinstance(colour, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", colour):
            raise CommandError(f"a gradient colour is '#rrggbb' or '#rgb', got {colour!r}")
        out.append((float(pos), colour.lower()))
    return sorted(out, key=lambda stop: stop[0])


def apply_net_props(layer: CPPNLayer, props: dict, z=None) -> None:
    """Set network settings (and optionally the latent) on a layer, as the set_net command does."""
    if props.get("output") == "rgba":  # older files: transparency as an output
        props = {**props, "output": "rgb", "alpha": True}
    elif props.get("output") in ("palette", "gradient"):  # what the UI calls the one-output mode
        props = {**props, "output": "mono"}
    for key, value in props.items():
        if key not in _NET_FIELDS:
            raise CommandError(f"unknown network setting {key!r}")
        if key == "init_groups":
            continue  # changed below, once the rest is set
        if key == "widths":
            value = [int(w) for w in value]
        elif key in ("z_dim", "fourier_dim"):
            value = int(value)
        elif key in ("inputs", "activations"):
            value = [str(s) for s in value]
        elif key == "image_inputs":
            value = [ImageInputSpec(**i) for i in value]
        elif key == "gradient":
            value = _gradient_stops(value)
        setattr(layer.net, key, value)
    if "init" in props:
        layer.net.init_groups = {}  # a draw sets every group
    if "init_groups" in props:
        layer.net.init_groups = fill_groups(layer.net, props["init_groups"])
    if z is not None:
        layer.z = [float(v) for v in z]
    if len(layer.z) != layer.net.z_dim and layer.net.z_dim >= 1:
        # a longer latent keeps the values it had (they may be hand-set) and seeds only the rest
        seeded = seeded_z(layer.net.seed, layer.net.z_dim)
        layer.z = (list(layer.z) + seeded[len(layer.z):])[: layer.net.z_dim]


# A pixel layer's raster grows, to reach a fill or a stroke, up to about this many pixels; past
# that its pixels get coarser instead.
MAX_GROWN_PIXELS = 24_000_000
GROW_STEP = 64


def _resized(rgba: np.ndarray, w: int, h: int) -> np.ndarray:
    """An (H, W, 4) uint8 straight-alpha raster resampled to (h, w), colours weighted by alpha."""
    t = torch.from_numpy(np.ascontiguousarray(rgba)).float().permute(2, 0, 1)[None] / 255.0
    rgb, a = t[:, :3] * t[:, 3:], t[:, 3:]
    both = torch.nn.functional.interpolate(torch.cat([rgb, a], 1), size=(h, w), mode="area" if w < rgba.shape[1] else "bilinear")
    a = both[:, 3:]
    rgb = both[:, :3] / a.clamp(min=1e-6)
    return (torch.cat([rgb, a], 1)[0].permute(1, 2, 0).clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()


class Session(TextOps, SelectionOps, MergeOps, GroupOps):
    def __init__(self, device, workdir: Path, home: Path, seed: int | None = None):
        self.device = torch.device(device)
        limit_memory(self.device)  # a step too big for the card fails, rather than crawl in borrowed memory
        self.workdir = Path(workdir)
        self.home = Path(home)
        self._projects_opened = 0
        self.ctx = RenderContext(
            self.device, AssetStore(self.workdir / "assets"), NetRegistry(self.device), find_layer=self.find_layer, picture_key=self.picture_key, doc=lambda: self.doc
        )
        self.presets = PresetStore(self.home)
        self.doc = Document(Canvas(3000, 2000, 300.0), [new_cppn_layer("Layer 1", self._seed(seed))])
        self._clipboard: list[_Copied] | _CopiedPixels = []  # outlives undo, and opening another project
        self.remembered: dict[object, set[str]] = {}  # for each open window, the pictures of selections it may bring back (selecting.py)
        self._originals: dict[str, dict] = {}  # for the edit being applied: new layer id -> its original weights
        self._edits: dict[str, dict] = {}  # and layer id -> its weights edited by hand (training carries on)
        self._trainings: dict[str, dict] = {}  # and new layer id -> where the layer it copies left off training
        self._copied_marks: dict[str, dict] = {}  # and new layer id -> the restore points of the layer it copies
        self._preset_ids: set[str] = set()  # and the layers whose weights a preset loads
        self.path: Path | None = None
        self.dirty = False
        self._undo: list[_Entry] = []
        self._redo: list[_Entry] = []
        self._base = _Entry("New project", "", "", op="new")  # where the history begins: only its row is used
        self._weights_version: dict[str, int] = {}
        self._recovery = self._read_recovery_meta()
        self.trainer: Trainer | None = None
        self.watch_grads = False  # whether runs record their gradients for the weights view (see Trainer.watch_grads)
        self._applying_gesture: str | None = None  # the gesture of the command being applied
        self._applying_layer: str | None = None  # and the layer it names, if one
        self._copies: list[str] = []  # and every layer it made by duplicating, in the order asked for
        self._segment: dict | None = None  # weights and step count when the current run segment began
        # layer id -> what was changed while it trained: [{step, kind, key, label, from?, to?, text, gesture}]
        self.train_events: dict[str, list[dict]] = {}
        self.events_version = 0
        self.notes: list[str] = []  # what a command has to tell whoever sent it, until they take it
        self._dropped: dict = {}  # layer id -> the original the command being applied took from it
        self._known_keys: dict | None = None  # while every key is worked out: those found so far

    # ------------------------------------------------------------------ state

    @staticmethod
    def _seed(seed: int | None) -> int:
        return secrets.randbelow(1_000_000) if seed is None else int(seed)

    def keys(self) -> dict:
        """What says which pictures are out of date: every layer's render key and mask key. A group's render
        key is that of what it holds, composited by itself."""
        self._known_keys = {}  # a layer in a group, or read by others, is asked for more than once
        try:
            return self._keys()
        finally:
            self._known_keys = None

    def _keys(self) -> dict:
        return {"renderKeys": {l.id: self.state_key(l) for l in self.doc.layers}, "maskKeys": {l.id: self.mask_key(l) for l in self.doc.layers}}

    def state(self) -> dict:
        state = {
            "doc": json.loads(doc_to_json(self.doc)),
            **self.keys(),
            # layers whose original (weights from before training) is kept, with a number that changes when it does
            "anchors": {l.id: self.ctx.nets.anchor_version(l) for l in self.doc.layers if isinstance(l, CPPNLayer) and self.ctx.nets.anchor(l) is not None},
            # layers whose training can be carried on, with the step it left off at
            "trainStates": {l.id: t["step"] for l in self.doc.layers if isinstance(l, CPPNLayer) and (t := self.ctx.nets.training(l)) is not None and t["step"] > 0},
            "undo": {
                "canUndo": bool(self._undo),
                "canRedo": bool(self._redo),
                "undoLabel": self._undo[-1].label if self._undo else None,
                "redoLabel": self._redo[-1].label if self._redo else None,
            },
            "project": {
                "path": str(self.path) if self.path else None,
                "name": self.path.name if self.path else "Untitled",
                "dirty": self.dirty,
            },
        }
        if self._recovery is not None:
            state["recovery"] = {"name": self._recovery["name"], "savedAt": self._recovery["savedAt"]}
        return state

    def find_layer(self, layer_id: str) -> Layer | None:
        return next((l for l in self.doc.layers if l.id == layer_id), None)

    def mask_key(self, layer: Layer, depth: int = 0) -> str | None:
        """Changes exactly when the layer's mask raster would: for a mask made from a layer, when
        that layer's picture, effects or own mask change."""
        mask = layer.mask
        if mask is None or not mask.layer:
            return mask_key(layer, self.doc.canvas)
        source = layer if mask.layer == layer.id else self.find_layer(mask.layer)
        parts: list = [mask.layer, mask.channel, _shape(self.doc.canvas)]
        if source is not None and depth < MAX_MASK_DEPTH:
            below = None if source is layer else self.mask_key(source, depth + 1)
            parts += [self.state_key(source), _effects_key(source), below, below is not None and source.mask.invert]
        return _digest(parts)

    def state_key(self, layer: Layer, depth: int = 0) -> str:
        """The layer's current render key, as reported in state(). A network reading other layers'
        pictures through its image inputs redraws when they change."""
        known = self._known_keys
        if known is None:
            return self._state_key(layer, depth)
        if (layer.id, depth) not in known:
            known[layer.id, depth] = self._state_key(layer, depth)
        return known[layer.id, depth]

    def _state_key(self, layer: Layer, depth: int) -> str:
        if isinstance(layer, GroupLayer):
            return self._group_key(layer, depth)
        key = render_key(layer, self._weights_version.get(layer.id, 0), self.doc.canvas)
        if not isinstance(layer, CPPNLayer) or depth >= MAX_MASK_DEPTH:
            return key
        sources = [i.layer for i in layer.net.image_inputs if i.layer]
        if not sources:
            return key
        return _digest([key, [self.picture_key(self.find_layer(s), depth + 1) for s in sources]])

    def picture_key(self, layer: Layer | None, depth: int = 0) -> str | None:
        """Changes exactly when the layer's picture as it looks (effects and mask) would."""
        if layer is None:
            return None
        return _digest([self.state_key(layer, depth), _effects_key(layer), self.mask_key(layer, depth), layer.mask is not None and layer.mask.invert])

    def new_history(self, label: str = "New project", op: str = "new") -> None:
        """Forget undo/redo and mark the document clean. `label` and `op` name where the history begins."""
        self._undo.clear()
        self._redo.clear()
        self._base = _Entry(label, "", "", op=op)
        self.dirty = False

    def _trim_history(self) -> None:
        """Keep the last UNDO_DEPTH steps. The last one let go is where the history now begins."""
        gone = self._undo[:-UNDO_DEPTH]
        if gone:
            last = gone[-1]
            self._base = _Entry(last.label, "", "", id=last.id, op=last.op, names=last.names, version=last.version)
            del self._undo[:-UNDO_DEPTH]

    # ---------------------------------------------------------------- history

    def steps(self) -> list[_Entry]:
        """Every step there is, oldest first: where the history begins, what can be undone, what can be redone."""
        return [self._base, *self._undo, *reversed(self._redo)]

    def history(self) -> tuple[list[dict], int]:
        """The steps as the History panel lists them, oldest first, and the id of the one the document is at."""
        return [e.row() for e in self.steps()], (self._undo[-1] if self._undo else self._base).id

    def jump(self, step_id: int) -> bool:
        """Undo or redo until the document is just after a step, as pressing either that many times
        does. False, and nothing done, when it is there already, when the step is gone, and for an
        undone step while a run is going on: ending the run deletes the undone steps."""
        if step_id == (self._undo[-1] if self._undo else self._base).id or all(e.id != step_id for e in self.steps()):
            return False
        if self.trainer is not None and self.trainer.status == "running" and any(e.id == step_id for e in self._redo):
            return False
        self.train_stop()  # the run becomes a step: count again
        at = next((n for n, e in enumerate(self.steps()) if e.id == step_id), None)
        if at is None:
            return False
        while len(self._undo) > at:
            self.undo()
        while len(self._undo) < at:
            self.redo()
        return True

    def step_doc(self, step_id: int) -> Document | None:
        """The document as it was just after a step."""
        steps = self.steps()
        at = next((n for n, e in enumerate(steps) if e.id == step_id), None)
        if at is None:
            return None
        if at:
            return doc_from_json(steps[at].after)
        return doc_from_json(steps[1].before if len(steps) > 1 else doc_to_json(self.doc))

    def step_weights(self, step_id: int, layer_id: str) -> dict | None:
        """A network's weights just after a step; None when no step changed them, so that they are the
        ones it has now."""
        steps = self.steps()
        at = next(n for n, e in enumerate(steps) if e.id == step_id)
        for e in reversed(steps[: at + 1]):
            if layer_id in e.after_weights:
                return e.after_weights[layer_id]
        return next((e.before_weights[layer_id] for e in steps[at + 1 :] if layer_id in e.before_weights), None)

    # --------------------------------------------------------------- commands

    def apply(self, cmd: dict, gesture: str | None = None) -> str | None:
        """Apply one command. Returns the id of a layer it created, if any. Raises CommandError."""
        if not isinstance(cmd, dict) or "op" not in cmd:
            raise CommandError("a command needs an 'op'")
        if cmd["op"] in _OLD_OPS:
            cmd = {**cmd, "op": _OLD_OPS[cmd["op"]]}
        if cmd["op"] == "fold_group":
            return self._op_fold_group(self.doc, cmd)
        handler = getattr(self, f"_op_{cmd['op']}", None)
        if handler is None:
            raise CommandError(f"unknown command {cmd['op']!r}")
        if self.trainer is not None and cmd["op"] in _RESTARTS_WEIGHTS and self._holds(cmd.get("id"), self.trainer.layer_id) and self._rebuilds(cmd):
            self.train_stop()  # the run ends, as its own undo step, before its network is replaced
        elif self.trainer is not None and cmd["op"] in MERGES and self.trainer.layer_id in self._merged_away(cmd):
            self.train_stop()
        before = doc_to_json(self.doc)
        outs = _out_columns(self.doc)
        new_doc = doc_from_json(before)
        self._originals, self._trainings, self._edits = {}, {}, {}
        self._copied_marks, self._preset_ids, self._copies, self._dropped = {}, set(), [], {}
        self._applying_gesture = gesture
        self._applying_layer = cmd.get("id") if isinstance(cmd.get("id"), str) else None
        try:
            label, created, copy_from = handler(new_doc, cmd)
            _fit_rates(new_doc, outs)
            validate(new_doc)
            missing = referenced_assets(new_doc) - set(self.ctx.assets.ids())
            if missing:
                raise CommandError(f"image {sorted(missing)[0]} has not been imported")
        except CommandError:
            raise
        except (DocumentError, layer_groups.OrderError) as e:
            raise CommandError(str(e)) from e
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
            raise CommandError(f"bad command: {e}") from e
        touches_weights = copy_from or self._edits or self._originals or self._trainings or self._copied_marks or self._preset_ids
        if not touches_weights and doc_to_json(new_doc) == before:
            return created  # nothing changed (e.g. a palette put back as it was): no undo step to land on
        selects = new_doc.selection != self.doc.selection
        regroups = [(l.id, l.group) for l in new_doc.layers] != [(l.id, l.group) for l in self.doc.layers]
        step = self._commit(new_doc, before, label, gesture, copy_from)
        if step is not None:
            step.selects = step.selects or selects
            step.regroups = step.regroups or regroups
            self._name_step(step, cmd, created)
        self._applying_layer = None
        self._log_changes(before, gesture)
        for i, kept in self._dropped.items():  # none when the step is gone: a gesture back where it began
            if self._undo and (i in self._undo[-1].before_weights or i in self._undo[-1].after_weights):
                self._undo[-1].originals.setdefault(i, kept)
        for layer in self.doc.layers:  # a copy keeps the original of the layer it was made from
            if layer.id in self._originals:
                self.ctx.nets.set_anchor(layer, self._originals[layer.id])
            if layer.id in self._trainings:  # and carries on its training, not a fresh start
                self.ctx.nets.set_training(layer, copy.deepcopy(self._trainings[layer.id]))
        return created

    def _name_step(self, step: _Entry, cmd: dict, created: str | None) -> None:
        """Note on an undo step the command it began with and the layers it changed, by the names they have now."""
        step.op = step.op or cmd["op"]
        now = {l.id: l.name for l in self.doc.layers}
        before = lambda: {l["id"]: l["name"] for l in json.loads(step.before)["layers"]}  # noqa: E731
        if cmd["op"] == "duplicate_layers":  # the layers copied, not the copies
            ids = [c["id"] for c in cmd["copies"]]
        elif cmd["op"] == "paste_layers":
            ids = list(now.keys() - before().keys())
        elif cmd["op"] in ("move_layers", "transform_layers", "place_layers"):
            ids = cmd.get("ids") or [*(cmd.get("layers") or {}), *(cmd.get("masks") or {})]
        else:
            ids = [i for i in (self._applying_layer or created,) if i is not None]
        was = before() if any(i not in now for i in ids) else {}
        for i in ids:
            if name := now.get(i) or was.get(i) or step.names.get(i):
                step.names[i] = name

    def _rebuilds(self, cmd: dict) -> bool:
        """Whether a command to the layer being trained replaces its network. A setting the network
        reads as it goes (the latent and input scales, the activations, the output's colours) does
        not: the run carries on with it, as it does with a changed training setting."""
        layer = self._layer_by_id(cmd.get("id"))
        if cmd["op"] != "set_net" or not isinstance(layer, CPPNLayer):
            return True
        probe = copy.deepcopy(layer)
        try:
            apply_net_props(probe, cmd.get("props") or {})
        except Exception:  # a bad command: it will be refused, and nothing is lost by ending the run
            return True
        return shape_signature(probe.net) != shape_signature(layer.net)

    def apply_all(self, commands: list[dict]) -> list[str]:
        """Apply several commands as one undo step and return the ids of all they created, in order. If
        one fails, the ones before it are taken back and the error says which it was."""
        kept = list(self._undo), list(self._redo), self._base, self.dirty
        gesture = f"batch-{secrets.token_hex(6)}"
        created = []
        for n, cmd in enumerate(commands, 1):
            try:
                made = self.apply(cmd, gesture)
                created += self._copies or ([made] if made else [])
            except CommandError as e:
                self._take_back(gesture, *kept)
                raise CommandError(f"command {n} of {len(commands)} failed: {e}") from e
        return created

    @contextlib.contextmanager
    def trial(self, commands: list[dict]):
        """Apply commands to look at the result, then put the document, weights and history back."""
        kept = list(self._undo), list(self._redo), self._base, self.dirty
        gesture = f"trial-{secrets.token_hex(6)}"
        try:
            for cmd in commands:
                self.apply(cmd, gesture)
            yield
        finally:
            self._take_back(gesture, *kept)

    def _take_back(self, gesture: str, undo: list, redo: list, base: _Entry, dirty: bool) -> None:
        if self._undo and self._undo[-1].gesture == gesture:
            self.undo()
        self._undo[:], self._redo[:], self._base, self.dirty = undo, redo, base, dirty

    def _clone_state(self, layer: CPPNLayer) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.ctx.nets.get(layer).state_dict().items()}

    def _bump(self, layer_id: str) -> None:
        self._weights_version[layer_id] = self._weights_version.get(layer_id, 0) + 1

    def _commit(self, new_doc: Document, before: str, label: str, gesture: str | None, copy_from: dict) -> _Entry | None:
        """Make `new_doc` the document. Returns the undo step this is, or is part of; None when a gesture
        ended where it began and left no step."""
        old = {l.id: l for l in self.doc.layers if isinstance(l, CPPNLayer)}
        new = {l.id: l for l in new_doc.layers if isinstance(l, CPPNLayer)}
        # a copy_from value is the id of a layer to copy weights from, or the weights themselves
        loads = {i: src for i, src in copy_from.items() if isinstance(src, dict) and i in new}
        copy_from = {i: src for i, src in copy_from.items() if not isinstance(src, dict)}
        changed = {
            i
            for i in old.keys() | new.keys()
            if i not in old or i not in new or shape_signature(old[i].net) != shape_signature(new[i].net)
        } | loads.keys()
        # a trained network that is only reshaped keeps what it learnt (load_overlap); a new seed or
        # new starting settings start it again from the seed
        reshaped = {
            i
            for i in changed - loads.keys()
            if i in old and i in new and old[i].trained_steps > 0 and reroll_signature(old[i].net) == reroll_signature(new[i].net)
        }
        for i in changed - reshaped:
            if i in old and i in new:
                new[i].trained_steps = 0  # these weights start again from the seed
        edits = {i: s for i, s in self._edits.items() if i in old and i in new and i not in changed}
        before_weights = {i: self._clone_state(old[i]) for i in changed | edits.keys() if i in old}
        before_training = {i: self.ctx.nets.training(old[i]) for i in changed if i in old}
        copies = {new_id_: self._clone_state(old[src]) for new_id_, src in copy_from.items()}
        marked = (changed & new.keys()) | self._copied_marks.keys() | (self._preset_ids & new.keys())
        before_marks = {i: self.ctx.nets.marks(i) for i in marked}

        old_doc, old_nets = self.doc, self.ctx.nets.snapshot(changed | copies.keys())
        self.doc = new_doc
        try:
            for i in changed:
                self.ctx.nets.drop(i)  # rebuilt from the seed on first use unless loaded below
            for new_id_, state in copies.items():
                self.ctx.nets.load_state(new[new_id_], state)
            for i, state in loads.items():
                load_matching(self.ctx.nets.get(new[i]), state)  # what no longer fits stays as seeded
            for i, state in edits.items():
                load_matching(self.ctx.nets.get(new[i]), state)
            for i in reshaped:
                load_overlap(self.ctx.nets.get(new[i]), before_weights[i], old[i].net)
            for i in changed & new.keys():
                self.ctx.nets.put_marks(i, {})  # a rebuilt network has none of its old restore points
            for i, marks in self._copied_marks.items():
                self.ctx.nets.put_marks(i, marks)
            for i in self._preset_ids & new.keys():
                self.ctx.nets.set_mark(new[i], "preset")
            after_marks = {i: self.ctx.nets.marks(i) for i in marked}
            after_weights = {i: self._clone_state(new[i]) for i in changed | edits.keys() if i in new}
        except Exception as e:  # e.g. out of memory: leave everything exactly as it was
            self.doc = old_doc
            self.ctx.nets.restore(old_nets)
            for i, marks in before_marks.items():
                self.ctx.nets.put_marks(i, marks)
            raise CommandError(f"that network could not be built: {e}") from e
        for i in edits:
            self._bump(i)
        self._dropped = self.ctx.nets.swap_anchors(dict.fromkeys(changed))  # a rebuilt network has no "original" until it is trained
        for i in changed:
            self._bump(i)
            self.ctx.nets.drop_training(i)  # and nothing to carry on from

        last = self._undo[-1] if self._undo else None
        if gesture is not None and last is not None and last.gesture == gesture:
            last.after = doc_to_json(new_doc)
            last.version = next(_numbers)
            if self._applying_layer is not None:
                last.layer_ids.add(self._applying_layer)
                if len(last.layer_ids) > 1 and label == last.label and label in _PLURAL_LABELS:
                    last.label = _PLURAL_LABELS[label]
            last.after_weights.update(after_weights)
            for i, state in before_weights.items():
                last.before_weights.setdefault(i, state)
            for i, state in before_training.items():
                last.before_training.setdefault(i, state)
                last.after_training[i] = None
            for i, marks in before_marks.items():
                last.before_marks.setdefault(i, marks)
            last.after_marks.update(after_marks)
            began, ended = json.loads(last.before), json.loads(last.after)
            # a layer the gesture made and took away again is on neither side of the step
            for doc_, kept in ((began, (last.before_weights, last.before_training, last.before_marks)), (ended, (last.after_weights, last.after_training, last.after_marks))):
                there = {l["id"] for l in doc_["layers"]}
                for states in kept:
                    for i in states.keys() - there:
                        del states[i]
            if _same_picture(began, ended) and not last.before_weights and not last.before_training:
                self._undo.pop()  # the gesture ended where it began (a cancelled transform): nothing to undo
                self._redo[:] = last.redo  # and nothing it took the place of
                self.dirty = True
                return None
        else:
            if last is not None:
                last.redo = []
            self._undo.append(_Entry(label, before, doc_to_json(new_doc), before_weights, after_weights, gesture, before_training, dict.fromkeys(before_training), before_marks, after_marks, {self._applying_layer} - {None}, list(self._redo)))
            self._trim_history()
        self._redo.clear()
        self.dirty = True
        return self._undo[-1]

    def _restore(self, doc_json: str, weights: dict, touched: set[str], training: dict, marks: dict) -> None:
        folded = {l.id: l.folded for l in self.doc.layers if isinstance(l, GroupLayer)}  # not for undo to change
        self.doc = doc_from_json(doc_json)
        layers = {l.id: l for l in self.doc.layers}
        for i in folded.keys() & layers.keys():
            layers[i].folded = folded[i]
        for i in touched:
            self.ctx.nets.drop(i)
            if i in weights:
                self.ctx.nets.load_state(layers[i], weights[i])
            self._bump(i)
        for i, state in training.items():
            if state is not None and isinstance(layers.get(i), CPPNLayer):
                self.ctx.nets.set_training(layers[i], state)
            else:
                self.ctx.nets.drop_training(i)
        for i, kept in marks.items():
            self.ctx.nets.put_marks(i, kept)
        if self.trainer is not None and self.trainer.layer_id in training:
            self.trainer = None  # its run was undone (or redone): the layer's kept state says where it is now
        self.dirty = True

    # --------------------------------------------------------------- training

    def _log_changes(self, before: str, gesture: str | None) -> None:
        """Note what an edit changed for the run going on, at the step it reached. The edits of one
        gesture (a drag) to one setting are one event, from where it began to where it ended."""
        trainer = self.trainer
        if trainer is None or trainer.status == "stopped":
            return
        found = events.changes(json.loads(before), json.loads(doc_to_json(self.doc)), trainer.layer_id)
        if not found:
            return
        log = self.train_events.setdefault(trainer.layer_id, [])
        for e in found:
            same = None
            if gesture is not None:
                for old in reversed(log):
                    if old.get("gesture") != gesture:
                        break
                    if old["key"] == e["key"]:
                        same = old
                        break
            if same is not None:
                same.update({k: v for k, v in e.items() if k != "from"})
                if "from" in same and same["from"] == same["to"]:
                    log.remove(same)
                else:
                    same["text"] = events.describe(same)
                continue
            log.append({"step": trainer.step, **e, "text": events.describe(e), "gesture": gesture})
        del log[:-500]
        self.events_version += 1

    def train_events_of(self, layer_id: str) -> list[dict]:
        return [{k: v for k, v in e.items() if k != "gesture"} for e in self.train_events.get(layer_id, [])]

    def _stamp_events(self) -> None:
        """Put each layer's event log in its training state, which the project file keeps."""
        for layer in self.doc.layers:
            state = self.ctx.nets.training(layer) if isinstance(layer, CPPNLayer) else None
            if state is not None:
                state["events"] = self.train_events_of(layer.id)

    def _read_events(self) -> None:
        """Take the event logs from the training states of a project just opened."""
        for layer in self.doc.layers:
            state = self.ctx.nets.training(layer) if isinstance(layer, CPPNLayer) else None
            if state and state.get("events"):
                self.train_events[layer.id] = [{**e, "gesture": None} for e in state["events"]]


    def _layer_by_id(self, layer_id: str) -> Layer | None:
        return next((l for l in self.doc.layers if l.id == layer_id), None)

    def train_start(self, layer_id: str) -> None:
        layer = self._layer_by_id(layer_id)
        if not isinstance(layer, CPPNLayer):
            raise CommandError("only CPPN layers can be trained")
        if layer.train is None or not any(trains(o, layer) for o in layer.train.objectives):
            raise CommandError("add an objective to train toward first")
        if layer_groups.marked(layer_groups.Order(self.doc.layers), layer):
            raise CommandError("this layer is part of the target: it is what other layers are trained toward")
        self.train_stop()
        self.ctx.nets.ensure_anchor(layer)  # the "original" the keep-the-look objectives compare against
        resume = self.ctx.nets.training(layer)
        if resume is None and layer.trained_steps > 0:
            # trained before its state was kept (an older project): at least the learning-rate
            # schedule carries on from the steps it has had, rather than from the top
            resume = {"step": layer.trained_steps, "optimizer": None, "trainable": None, "opt": None, "history": [], "keep_every": 1}
        self.trainer = Trainer(layer_id, self.ctx, resume=resume)  # carries on where it left off
        self.trainer.watch_grads = self.watch_grads
        if self.trainer.step == 0 and self.train_events.pop(layer_id, None):  # a fresh start: the marks of earlier runs are not this run's
            self.events_version += 1
        self._open_segment()

    def _keep_training(self, ended: bool = False) -> None:
        """Store where the run is, so the layer's next run (or a copy's) carries on from here.
        A run that has ended was stored when it did (`ended`); its layer may have changed since."""
        trainer = self.trainer
        if trainer is not None and trainer.status == "stopped" and not ended:
            return
        layer = self._layer_by_id(trainer.layer_id) if trainer is not None else None
        state = trainer.state() if isinstance(layer, CPPNLayer) else None
        if state is not None:
            self.ctx.nets.set_training(layer, state)

    def train_reset(self, layer_id: str) -> None:
        """Forget where the layer's training left off: its next run starts at step 0 with a new
        optimiser and an empty chart. The picture is not touched."""
        if self.trainer is not None and self.trainer.layer_id == layer_id:
            self.train_stop()
            self.trainer = None
        layer = self._layer_by_id(layer_id)
        if isinstance(layer, CPPNLayer):  # an empty state, so that the steps it has had do not bring the schedule back
            self.ctx.nets.set_training(layer, {"step": 0, "optimizer": None, "trainable": None, "opt": None, "history": [], "keep_every": 1})
        if self.train_events.pop(layer_id, None):
            self.events_version += 1
        self.dirty = True

    def train_history(self, layer_id: str) -> dict:
        """{"step", "history", "events"} of the layer's training so far, running or not."""
        self._keep_training()
        layer = self._layer_by_id(layer_id)
        state = self.ctx.nets.training(layer) if isinstance(layer, CPPNLayer) else None
        events_ = self.train_events_of(layer_id)
        return {"step": state["step"], "history": state["history"], "events": events_} if state else {"step": 0, "history": [], "events": events_}

    def train_anchor(self, layer_id: str) -> None:
        """Make the layer's picture as it is now its "original"."""
        layer = self._layer_by_id(layer_id)
        if not isinstance(layer, CPPNLayer):
            raise CommandError("only CPPN layers have an original look")
        self.ctx.nets.set_anchor(layer)
        self.dirty = True

    def original_image(self, layer_id: str, long_side: int = 160) -> np.ndarray | None:
        """(h, w, 3) uint8: the layer drawn with its kept original weights, as training compares it
        (after its effects when training goes through them); None when no original is kept."""
        layer = self._layer_by_id(layer_id)
        anchor = self.ctx.nets.anchor(layer) if isinstance(layer, CPPNLayer) else None
        if anchor is None:
            return None
        canvas, device = self.doc.canvas, self.device
        scale = max(16, min(int(long_side), 512)) / max(canvas.width_px, canvas.height_px)
        region = canvas_region(canvas, max(1, round(canvas.width_px * scale)), max(1, round(canvas.height_px * scale)))
        original = CPPNNet(layer.net)
        original.load_state_dict(anchor)
        original.to(device)
        flat = to_layer_space(region_grid(region, device), layer.transform).reshape(-1, 2)
        with torch.no_grad():
            inputs = build_inputs(layer.net, flat, self.ctx, canvas.width_px / canvas.height_px, pixel_size(region) / layer.transform.scale)
            rgba = to_rgba(original(inputs, torch.tensor(layer.z, dtype=torch.float32, device=device)), layer.net)
        rgba = rgba.reshape(region.height, region.width, 4).clamp(0, 1)
        if through(layer):  # what training compares the layer's original with: the layer as the canvas shows it
            rgb = effected(rgba, layer, trained_effects(layer), space_on(region, layer, canvas))[..., :3].clamp(0, 1)
        else:
            rgb = rgba[..., :3]
        return (rgb * 255).round().to(torch.uint8).reshape(region.height, region.width, 3).cpu().numpy()

    def objective_aim(self, layer_id: str, objective_id: str, long_side: int = 160, outside: str | None = None, plain: bool = False) -> np.ndarray:
        """(h, w, 4) uint8: what a picture objective trains the layer toward, its fade included.
        `outside` shows it as another Outside choice would, without changing the document. `plain`
        is the target itself, see-through only where it is empty; a Style, Detail or Weight anchor
        goal always gives that. A falloff, which has no target, gives noise that falls off so."""
        layer = self._layer_by_id(layer_id)
        objectives = layer.train.objectives if isinstance(layer, CPPNLayer) else []
        o = next((o for o in objectives if o.id == objective_id), None)
        if o is None:
            raise CommandError("this layer has no such objective")
        if o.kind in REGULARISERS:
            raise CommandError("this goal acts on the network: it has no picture")
        falloff = o.kind == "spectral" and o.spectrum == "slope"
        if o.kind != "image":  # the picture compared against, nothing asked of the transparency
            plain = True
            o = dataclasses.replace(o, kind="image", channels="rgb", source="original" if o.kind == "anchor" else o.source)
        if outside is not None:
            if outside not in ("free", "clear", "fade"):
                raise CommandError(f"unknown outside {outside!r}")
            o = dataclasses.replace(o, outside=outside)
        canvas = self.doc.canvas
        scale = max(16, min(int(long_side), 512)) / max(canvas.width_px, canvas.height_px)
        width, height = max(1, round(canvas.width_px * scale)), max(1, round(canvas.height_px * scale))
        if falloff:
            return (falloff_picture(width, height, o.beta) * 255).round().to(torch.uint8).numpy()
        try:
            rgba = Trainer(layer.id, self.ctx).aim(self.doc, layer, o, width, height, plain)
        except ValueError as e:  # nothing to aim at, a layer that is gone
            raise CommandError(str(e)) from e
        return (rgba.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()

    def objective_edges(self, layer_id: str, objective_id: str, long_side: int = 112) -> np.ndarray:
        """(h, w) uint8: the target's edges as wide as an image goal's Edge size reads them (see Trainer.edge_picture)."""
        layer = self._layer_by_id(layer_id)
        objectives = layer.train.objectives if isinstance(layer, CPPNLayer) and layer.train else []
        o = next((o for o in objectives if o.id == objective_id and o.kind == "image"), None)
        if o is None:
            raise CommandError("this layer has no such image goal")
        try:
            edges = Trainer(layer.id, self.ctx).edge_picture(self.doc, layer, o, max(16, min(int(long_side), 512)))
        except ValueError as e:  # nothing to aim at, a layer that is gone
            raise CommandError(str(e)) from e
        return (edges * 255).round().to(torch.uint8).cpu().numpy()

    def objective_chart(self, layer_id: str, objective_id: str, long_side: int = 128) -> dict:
        """What a goal's chart draws: the layer as it is now beside what the goal aims at (see
        Trainer.chart). Asked of a trainer kept for charts, so their targets are worked out once;
        it borrows the running trainer's feature network rather than load a second."""
        layer = self._layer_by_id(layer_id)
        objectives = layer.train.objectives if isinstance(layer, CPPNLayer) and layer.train else []
        o = next((o for o in objectives if o.id == objective_id), None)
        if o is None:
            raise CommandError("this layer has no such goal")
        canvas = self.doc.canvas
        scale = max(16, min(int(long_side), 256)) / max(canvas.width_px, canvas.height_px)
        width, height = max(8, round(canvas.width_px * scale)), max(8, round(canvas.height_px * scale))
        charts = getattr(self, "_charts", None)
        if charts is None or charts.layer_id != layer_id:
            charts = self._charts = Trainer(layer_id, self.ctx)
        # its targets are kept by their settings; what those leave out (another network's weights, what a mask or an
        # image input reads from another layer) shows in the layers' picture keys
        looks = [self.picture_key(l) for l in self.doc.layers if l.id != layer_id]
        if getattr(charts, "looks", None) != looks:
            charts._targets.clear()
            charts.looks = looks
        if charts._vgg is None and self.trainer is not None and self.trainer._vgg is not None:
            charts._vgg = self.trainer._vgg
        try:
            return charts.chart(self.doc, layer, o, width, height)
        except ValueError as e:  # nothing to aim at, a layer that is gone, no anchor yet
            raise CommandError(str(e)) from e

    def training_samples(self, layer_id: str, most: int = 2000) -> dict:
        """Where a training step looks, as fractions of the canvas from its top-left: the box its
        grid covers (Area fits it to the targets), the grid's size, how many pixels or points a
        step compares, and for Scatter up to `most` of the points one step draws. Asked of a
        trainer of its own, so nothing changes."""
        layer = self._layer_by_id(layer_id)
        if not isinstance(layer, CPPNLayer):
            raise CommandError("this layer does not train")
        if layer.train is None:
            layer = dataclasses.replace(layer, train=TrainSpec())
        canvas = self.doc.canvas
        aspect = canvas.width_px / canvas.height_px
        trainer = self.trainer
        if trainer is not None and trainer.layer_id == layer_id and trainer.status != "stopped" and trainer.spots is not None and layer.train.sampling == "scatter":
            # while the layer trains: the points its last step really drew, which change every step
            _, region, spots = trainer.spots
            g = canvas_region(canvas, *_training_grid(layer.train.resolution, aspect))
            pictures = [o for o in layer.train.objectives if trains(o, layer) and o.kind == "image"]
            fit = fitted_goals(layer, pictures)
            focus = trainer._focus[1][0] if fit and trainer._focus is not None else None  # the grid the others train on now
            got = {"sampling": "scatter", "region": region, "count": layer.train.points or g.width * g.height, "points": to_document(region, spots[: max(1, int(most))]),
                   "scattered": [o.id for o in pictures if pointwise(o)], "fitted": [o.id for o in fit], "fitted_region": focus}
        else:
            try:
                got = Trainer(layer.id, self.ctx).samples(self.doc, layer, max(1, min(int(most), layer.train.points or 10**9)))
            except ValueError as e:  # a target that is gone
                raise CommandError(str(e)) from e
        def fractions(r):
            return [round((r.x0 + aspect) / (2 * aspect), 4), round((r.y0 + 1) / 2, 4), round((r.x1 + aspect) / (2 * aspect), 4), round((r.y1 + 1) / 2, 4)]

        r = got["region"]
        box = fractions(r)
        fitted = got.get("fitted_region")
        points = []
        if got["sampling"] == "scatter":
            xy = got["points"].cpu()
            points = [[round(float((x + aspect) / (2 * aspect)), 4), round(float((y + 1) / 2), 4)] for x, y in xy.tolist()]
        return {"sampling": got["sampling"], "grid": [r.width, r.height], "box": box, "count": got["count"], "points": points,
                "scattered": got.get("scattered", []), "fitted": got.get("fitted", []), "fitted_box": fractions(fitted) if fitted is not None else None}

    def training_patches(self, layer_id: str) -> dict:
        """The patches a layer's training looks at, for showing: how many, their size in pixels,
        their boxes as fractions of the canvas from its top-left (the drawn ones first: `drawn` says
        how many), and a picture of them side by
        side as a PNG data URL. While the layer trains they are the ones its last step used, with
        what the layer made of each in a second row; otherwise an example of its targets, asked
        of a trainer of its own. Nothing to show unless the layer trains on patches."""
        layer = self._layer_by_id(layer_id)
        if not isinstance(layer, CPPNLayer):
            raise CommandError("this layer does not train")
        nothing = {"count": 0, "drawn": 0, "size": 0, "rows": 0, "step": None, "zoom": None, "boxes": [], "sheet": None}
        if layer.train is None or layer.train.sampling != "patches":
            return nothing
        trainer = self.trainer
        if trainer is not None and trainer.layer_id == layer_id and trainer.status != "stopped" and trainer.look is not None:
            look = trainer.look
        else:
            try:
                look = Trainer(layer.id, self.ctx).patch_example(self.doc, layer)
            except ValueError as e:  # a target that is gone
                raise CommandError(str(e)) from e
        if look is None:
            return nothing
        aspect = self.doc.canvas.width_px / self.doc.canvas.height_px
        boxes = [[round((x0 + aspect) / (2 * aspect), 4), round((y0 + 1) / 2, 4), round((x1 + aspect) / (2 * aspect), 4), round((y1 + 1) / 2, 4)] for x0, y0, x1, y1 in look["boxes"].cpu().tolist()]
        boxes = [[min(1.0, max(0.0, v)) for v in box] for box in boxes]

        def row(rgb: torch.Tensor, there: torch.Tensor) -> torch.Tensor:  # (K, P, P, 3) over mid grey -> (P, K * P, 3)
            shown = rgb * there + 0.5 * (1.0 - there)
            return torch.cat(list(shown), dim=1)

        rows = [row(look["target"][..., :3], look["target"][..., 3:4])]
        if look["made"] is not None:
            rows.append(row(look["made"][..., :3], look["made"][..., 3:4]))
        buf = io.BytesIO()
        Image.fromarray((torch.cat(rows, dim=0).clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()).save(buf, format="PNG")
        sheet = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        return {"count": len(boxes), "drawn": look.get("drawn", 0), "size": look["size"], "rows": len(rows), "step": look["step"], "zoom": [round(look["zoom"][0], 3), round(look["zoom"][1], 3)], "boxes": boxes, "sheet": sheet}

    def _open_segment(self) -> None:
        layer = self._layer_by_id(self.trainer.layer_id)
        below = self._undo[-1] if self._undo else None  # the history step the run comes after
        self._segment = {"weights": self._clone_state(layer), "step": self.trainer.step, "training": self.ctx.nets.training(layer), "below": below}

    @contextlib.contextmanager
    def _run_so_far(self):
        """The document as it would be if the run going on stopped here, for writing it to a file: its
        steps counted, its weights kept as the "trained" restore point. All put back afterwards, as
        the run's own undo step does this when it ends."""
        self._keep_training()
        self._stamp_events()
        trainer, segment = self.trainer, self._segment
        layer = self._layer_by_id(trainer.layer_id) if trainer is not None and segment is not None else None
        steps = trainer.step - segment["step"] if isinstance(layer, CPPNLayer) else 0
        if steps <= 0:
            yield
            return
        nets = self.ctx.nets
        trained, marks = layer.trained_steps, nets.marks(layer.id)
        with trainer.as_shown(nets.get(layer)):
            try:
                layer.trained_steps = trained + steps
                nets.set_mark(layer, "trained")
                yield
            finally:
                layer.trained_steps = trained
                nets.put_marks(layer.id, marks)

    def _close_segment(self) -> None:
        """Make the steps since start/resume one undo step."""
        self._keep_training()
        trainer, segment, self._segment = self.trainer, self._segment, None
        if trainer is None or segment is None:
            return
        layer = self._layer_by_id(trainer.layer_id)
        steps = trainer.step - segment["step"]
        if not isinstance(layer, CPPNLayer) or steps <= 0:
            return
        before = doc_to_json(self.doc)
        layer.trained_steps += steps
        entry = _Entry("Train layer", before, doc_to_json(self.doc), {layer.id: segment["weights"]}, {layer.id: self._clone_state(layer)}, op="train", names={layer.id: layer.name})
        entry.before_training, entry.after_training = {layer.id: segment["training"]}, {layer.id: self.ctx.nets.training(layer)}
        entry.before_marks = {layer.id: self.ctx.nets.marks(layer.id)}
        self.ctx.nets.set_mark(layer, "trained")
        entry.after_marks = {layer.id: self.ctx.nets.marks(layer.id)}
        # the run goes in the history where it began: edits made while it ran (a stroke, a setting)
        # stay above it, so Ctrl+Z takes them back first. Not when one of them changed the network.
        below = segment["below"]
        start = next((n + 1 for n in range(len(self._undo) - 1, -1, -1) if self._undo[n] is below), 0) if below is not None else 0
        later = self._undo[start:]
        if later and not any(layer.id in e.before_weights or layer.id in e.after_weights or layer.id in e.before_training or layer.id in e.before_marks for e in later):
            entry.before, entry.after = later[0].before, _add_steps(later[0].before, layer.id, steps)
            entry.names = {l["id"]: l["name"] for l in json.loads(entry.before)["layers"] if l["id"] == layer.id}  # what it was called then
            for e in later:
                e.before, e.after = _add_steps(e.before, layer.id, steps), _add_steps(e.after, layer.id, steps)
                e.version = next(_numbers)  # they now come after the run
            self._undo.insert(start, entry)
        else:
            self._undo.append(entry)
        self._trim_history()
        self._redo.clear()
        self._bump(layer.id)
        self.dirty = True

    def train_pause(self) -> None:
        if self.trainer is not None and self.trainer.status == "running":
            self.trainer.status = "paused"
            self._close_segment()

    def train_resume(self) -> None:
        if self.trainer is not None and self.trainer.status == "paused":
            self.trainer.status, self.trainer.message = "running", None
            self._open_segment()

    def train_stop(self) -> None:
        if self.trainer is not None:
            self._close_segment()
            self.trainer.status = "stopped"

    def train_run(self, budget_s: float, until_step: int | None = None, between=None, waiting=None) -> dict | None:
        """One slice of training, ending early at `until_step`. None when nothing is running.
        `between` is called between the chunks of a heavy step, and `waiting` after each step (see
        Trainer.run)."""
        trainer = self.trainer
        if trainer is None or trainer.status != "running":
            return None
        step = trainer.step
        result = trainer.run(self.doc, budget_s, until_step, between, waiting)
        if trainer.step > step and self.trainer is trainer:  # not a document opened meanwhile, between two chunks
            self.dirty = True  # the weights have moved on from the saved ones
        if trainer.notices:  # what the run has to tell: a mark under the loss chart, not a reason for stopping
            log = self.train_events.setdefault(trainer.layer_id, [])
            for text in trainer.notices:
                log.append({"step": trainer.step, "kind": "train", "key": "notice", "label": text, "text": text, "gesture": None})
            trainer.notices.clear()
            self.events_version += 1
        if result["preview"]:
            self._bump(trainer.layer_id)  # the layer's picture changed: its render key must too
        if trainer.status == "stopped":  # it stopped itself: a step limit, or trouble
            self._keep_training(ended=True)
            self._close_segment()
        return result

    def release_memory(self) -> None:
        """Give back the video memory that is not needed right now: what a run that has stopped
        kept for its steps, and what PyTorch holds on to for reuse. For when the engine has gone
        quiet; the next render or step simply asks the card again."""
        if self.trainer is not None and self.trainer.status == "stopped":
            self.trainer.release()
        release(self.device)

    def set_watch_grads(self, on: bool) -> None:
        """Have the run (and the runs started later) record its gradients, or stop doing so."""
        self.watch_grads = bool(on)
        if self.trainer is not None:
            self.trainer.watch_grads = self.watch_grads

    def grads(self, layer_id: str) -> dict | None:
        """Which way training pulls the layer's weights, and how the gradient is shared between its
        layers, while it trains with its gradients watched (see Trainer.grads). None otherwise."""
        trainer = self.trainer
        layer = self._layer_by_id(layer_id)
        if trainer is None or trainer.layer_id != layer_id or trainer.status == "stopped" or not isinstance(layer, CPPNLayer):
            return None
        return trainer.grads(self.ctx.nets.get(layer))

    def undo(self) -> bool:
        self.train_stop()
        if not self._undo:
            return False
        entry = self._undo.pop()
        for e in (entry, *self._undo[-1:]):
            e.redo = []
        self._restore(entry.before, entry.before_weights, entry.before_weights.keys() | entry.after_weights.keys(), entry.before_training, entry.before_marks)
        entry.originals = self.ctx.nets.swap_anchors(entry.originals)
        self._redo.append(entry)
        return True

    def redo(self) -> bool:
        self.train_stop()
        if not self._redo:
            return False
        entry = self._redo.pop()
        self._restore(entry.after, entry.after_weights, entry.before_weights.keys() | entry.after_weights.keys(), entry.after_training, entry.after_marks)
        entry.originals = self.ctx.nets.swap_anchors(entry.originals)
        self._undo.append(entry)
        return True

    # Each handler mutates `doc` (a copy) and returns (undo label, created layer id, {new id: id to copy weights from}).

    def _op_set_layer(self, doc, cmd):
        layer, props = _find(doc, cmd["id"]), cmd["props"]
        for key, value in props.items():
            if key not in _LAYER_LABELS:
                raise CommandError(f"unknown layer property {key!r}")
            if key == "transform" and isinstance(layer, GroupLayer):
                raise CommandError("transform_layers moves, turns and scales a group, with what it holds")
            if key == "clip" and value and layer_groups.is_lowest(doc, layer):
                raise CommandError("there is no layer below this one to clip to")
            if key == "adjust":  # `adjust` (exposure, contrast, ...) is applied as effects at the start of the chain
                try:
                    apply_adjust_props(layer, value, lambda kind, params: self._checked_params(effect_registry.effects()[kind], params))
                except ValueError as e:
                    raise CommandError(str(e)) from e
            elif key == "transform":
                _merge(getattr(layer, key), value)
            else:
                setattr(layer, key, value)
            if key == "name" and isinstance(layer, TextLayer):
                layer.named = True  # the name no longer follows the text
        label = _layer_label(props) if len(props) == 1 else "Edit layer"
        return label, None, {}

    def _effect(self, layer, effect_id):
        for e in layer.effects:
            if e.id == effect_id:
                return e
        raise CommandError(f"no effect with id {effect_id!r}")

    @staticmethod
    def _effect_label(effect) -> str:
        mod = effect_registry.effects().get(effect.kind)
        return mod.SPEC.label if mod is not None else effect.kind

    @staticmethod
    def _checked_params(mod, params: dict) -> dict:
        try:
            return check_params(mod.SPEC, params)
        except ValueError as e:
            raise CommandError(f"{mod.SPEC.label}: {e}") from e

    def _op_add_effect(self, doc, cmd):
        layer, kind = _find(doc, cmd["id"]), cmd["kind"]
        mod = effect_registry.effects().get(kind)
        if mod is None:
            raise CommandError(f"unknown effect {kind}")
        params = cmd.get("params") or {}
        if not isinstance(params, dict):
            raise CommandError("effect params must be an object")
        params = self._checked_params(mod, params)
        at = cmd.get("at")
        if at is not None and not 0 <= int(at) <= len(layer.effects):
            raise CommandError(f"effect position {at} is out of range")
        effect = Effect(id=f"fx-{secrets.token_hex(3)}", kind=kind, params=params)
        layer.effects.insert(len(layer.effects) if at is None else int(at), effect)
        return f"Add {mod.SPEC.label}", effect.id, {}

    def _op_set_effect(self, doc, cmd):
        effect = self._effect(_find(doc, cmd["id"]), cmd["effect"])
        props = cmd["props"]
        for key, value in props.items():
            if key == "enabled":
                effect.enabled = value
            elif key == "params":
                if not isinstance(value, dict):
                    raise CommandError("effect params must be an object")
                mod = effect_registry.effects().get(effect.kind)
                effect.params = {**effect.params, **(self._checked_params(mod, value) if mod is not None else value)}
            else:
                raise CommandError(f"unknown effect property {key!r}")
        return f"{self._effect_label(effect)} settings", None, {}

    def _op_move_effect(self, doc, cmd):
        layer = _find(doc, cmd["id"])
        effect, to = self._effect(layer, cmd["effect"]), int(cmd["to"])
        if not 0 <= to < len(layer.effects):
            raise CommandError(f"effect position {to} is out of range")
        layer.effects.remove(effect)
        layer.effects.insert(to, effect)
        return f"Move {self._effect_label(effect)}", None, {}

    def _op_remove_effect(self, doc, cmd):
        layer = _find(doc, cmd["id"])
        effect = self._effect(layer, cmd["effect"])
        layer.effects.remove(effect)
        return f"Remove {self._effect_label(effect)}", None, {}

    def _op_set_net(self, doc, cmd):
        layer = _find(doc, cmd["id"])
        if not isinstance(layer, CPPNLayer):
            raise CommandError("only CPPN layers have a network")
        apply_net_props(layer, cmd["props"])
        palette = cmd["props"] and set(cmd["props"]) <= {"gradient", "gradient_loop", "gradient_space"}
        return ("Palette" if palette else "Edit network"), None, {}

    def _op_apply_preset(self, doc, cmd):
        """A preset's whole recipe (as the UI merged it with what is locked), its latent and its weights."""
        layer = _find(doc, cmd["id"])
        if not isinstance(layer, CPPNLayer):
            raise CommandError("only CPPN layers have a network")
        name = str(cmd["name"])
        apply_net_props(layer, cmd.get("props", {}), cmd.get("z"))
        weights = self.presets.weights(name)
        self._preset_ids.add(layer.id)
        return f"Preset: {name}", None, ({layer.id: weights} if weights else {})

    def _op_set_train(self, doc, cmd):
        layer = _find(doc, cmd["id"])
        if not isinstance(layer, CPPNLayer):
            raise CommandError("only CPPN layers can be trained")
        spec = layer.train if layer.train is not None else TrainSpec()
        for key, value in cmd["props"].items():
            if key not in _TRAIN_FIELDS:
                raise CommandError(f"unknown training setting {key!r}")
            setattr(spec, key, [Objective(**o) for o in value] if key == "objectives" else value)
        fold_freeze_readout(spec, layer.net)
        layer.train = spec
        return "Training settings", None, {}

    def _rated(self, doc, cmd) -> tuple[CPPNLayer, tuple]:
        """The layer and the (column, neuron, input) a rate command names, checked against its network."""
        layer = _find(doc, cmd["id"])
        if not isinstance(layer, CPPNLayer):
            raise CommandError("only CPPN layers have learning rates")
        sizes = wview.chain_sizes(layer.net)
        column, neuron, inp = cmd.get("column"), cmd.get("neuron"), cmd.get("input")
        if column is None and (neuron is not None or inp is not None) or neuron is None and inp is not None:
            raise CommandError("name a column for a neuron, and a neuron for an input")
        if column is not None and (isinstance(column, bool) or not 1 <= int(column) < len(sizes)):
            raise CommandError(f"the network's columns of neurons are 1 to {len(sizes) - 1}")
        if neuron is not None and not 0 <= int(neuron) < sizes[int(column)]:
            raise CommandError(f"that column has {sizes[int(column)]} neurons")
        if inp is not None and not 0 <= int(inp) < sizes[int(column) - 1]:
            raise CommandError(f"that neuron has {sizes[int(column) - 1]} inputs")
        return layer, tuple(None if v is None else int(v) for v in (column, neuron, inp))

    def _op_set_rate(self, doc, cmd):
        """The learning rate of a `column` of neurons (1 the first, as in the weights view), one `neuron`
        in it or one `input` weight of that neuron: a `scale` of the rate (0 to 10) and/or `frozen`.
        What the command leaves out keeps its value (1 and not frozen at first); an entry back at 1
        and not frozen is removed."""
        layer, (column, neuron, inp) = self._rated(doc, cmd)
        if column is None:
            raise CommandError("name the column whose learning rate to set")
        spec = layer.train if layer.train is not None else TrainSpec()
        rates = [dict(r) for r in spec.rates]
        old = next((r for r in rates if (r["column"], r["neuron"], r["input"]) == (column, neuron, inp)), None)
        entry = {"column": column, "neuron": neuron, "input": inp, "scale": 1.0, "frozen": False, **(old or {})}
        if "scale" in cmd:
            scale = cmd["scale"]
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or not 0 <= scale <= 10:
                raise CommandError("a learning rate's scale must be from 0 to 10")
            entry["scale"] = float(scale)
        if "frozen" in cmd:
            if not isinstance(cmd["frozen"], bool):
                raise CommandError("frozen must be true or false")
            entry["frozen"] = cmd["frozen"]
        plain = entry["scale"] == 1.0 and not entry["frozen"]
        if old is None:
            rates += [] if plain else [entry]
        else:  # in its place in the list
            rates = [entry if r is old else r for r in rates if not (r is old and plain)]
        spec.rates = rates
        layer.train = spec
        if "scale" in cmd or "frozen" not in cmd:
            return "Learning rate", None, {}
        return ("Freeze" if cmd["frozen"] else "Unfreeze"), None, {}

    def _op_reset_rates(self, doc, cmd):
        """Clear learning rates: every one, or a `column`'s (its neurons' and weights' too), a `neuron`'s
        (its weights' too) or one `input` weight's."""
        layer, (column, neuron, inp) = self._rated(doc, cmd)
        if layer.train is not None:

            def gone(r) -> bool:
                return (
                    (column is None or r["column"] == column)
                    and (neuron is None or r["neuron"] == neuron)
                    and (inp is None or r["input"] == inp)
                )

            layer.train.rates = [r for r in layer.train.rates if not gone(r)]
        return "Reset learning rates", None, {}

    # ---------------------------------------------------------------- weights

    def weights(self, layer_id: str, ref: bool = False) -> dict:
        """The layer's weights as a chain of matrices (see net/weights.py), each row a neuron's
        incoming weights, as base64 float32 row-major; and what the first layer reads and the last writes.
        `status` says where they stand: "training", "trained", "preset", "seed" or "edited". With `ref`,
        also the weights to show the change from: {"name", "layers"} or None (see _reference)."""
        layer = self._layer_by_id(layer_id)
        if not isinstance(layer, CPPNLayer):
            raise CommandError("only CPPN layers have weights")
        net = self.ctx.nets.get(layer)
        status = self._weights_status(layer, net)
        extra = {}
        if ref:
            name, state = self._reference(layer, status)
            if state is None:
                extra["ref"] = None
            else:
                with torch.inference_mode(False):
                    other = CPPNNet(layer.net)
                    other.load_state_dict(state)
                extra["ref"] = {"name": name, "layers": _chain_json(other)}
        return {
            "layers": _chain_json(net),
            "status": status,
            **extra,
            "inputs": wview.input_labels(layer.net),
            "outputs": wview.output_labels(layer.net),
            "version": self._weights_version.get(layer_id, 0),
            "original": self.ctx.nets.anchor(layer) is not None,
            "restore": ["seed"] + [k for k in ("preset", "trained") if self.ctx.nets.mark(layer, k) is not None],
        }

    def _weights_status(self, layer: CPPNLayer, net: CPPNNet) -> str:
        trainer = self.trainer
        if trainer is not None and trainer.layer_id == layer.id and trainer.status == "running":
            return "training"
        have = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        for kind in ("trained", "preset"):
            mark = self.ctx.nets.mark(layer, kind)
            if mark is not None and _same_state(have, mark):
                return kind
        if _same_state(have, build_network(layer.net, "cpu").state_dict()):
            return "seed"
        return "edited"

    def _reference(self, layer: CPPNLayer, status: str) -> tuple[str | None, dict | None]:
        """What a change view compares with: the original (from before training) while training or
        just trained; for hand edits the newest restore point (trained, preset, else the seed)."""
        if status in ("training", "trained"):
            anchor = self.ctx.nets.anchor(layer)
            return ("original", anchor) if anchor is not None else (None, None)
        if status != "edited":
            return None, None
        for kind in ("trained", "preset"):
            mark = self.ctx.nets.mark(layer, kind)
            if mark is not None:
                return kind, mark
        return "seed", build_network(layer.net, "cpu").state_dict()

    def _editable(self, doc, cmd) -> tuple[CPPNLayer, CPPNNet]:
        """The layer and a copy of its network to edit; the edit is kept for _commit."""
        layer = _find(doc, cmd["id"])
        live = self._layer_by_id(layer.id)
        if not isinstance(layer, CPPNLayer) or not isinstance(live, CPPNLayer):
            raise CommandError("only CPPN layers have weights")
        if shape_signature(layer.net) != shape_signature(live.net):
            raise CommandError("change the network or its weights, not both in one step")
        with torch.inference_mode(False):
            net = CPPNNet(layer.net)
            net.load_state_dict(self._clone_state(live))
        return layer, net

    @staticmethod
    def _where(chain, cmd) -> tuple[int | None, int | None, int | None]:
        """The layer, neuron and input a command names (None: all of them), checked against the chain."""
        i, j, k = cmd.get("layer"), cmd.get("neuron"), cmd.get("input")
        if i is None and (j is not None or k is not None) or j is None and k is not None:
            raise CommandError("name a layer for a neuron, and a neuron for an input")
        if i is not None and not 0 <= int(i) < len(chain):
            raise CommandError(f"the network has {len(chain)} layers of weights")
        if j is not None:
            rows, cols = chain[int(i)][0][0].shape[0], sum(p.shape[1] for p in chain[int(i)][0])
            if not 0 <= int(j) < rows:
                raise CommandError(f"that layer has {rows} neurons")
            if k is not None and not 0 <= int(k) < cols:
                raise CommandError(f"that neuron has {cols} inputs")
        return (None if i is None else int(i)), (None if j is None else int(j)), (None if k is None else int(k))

    def _op_set_weights(self, doc, cmd):
        """One neuron's incoming `weights` (all of them) and/or `bias`, or one weight (`input`, `value`)."""
        layer, net = self._editable(doc, cmd)
        chain = wview.chain(net)
        i, j, k = self._where(chain, cmd)
        if j is None:
            raise CommandError("name the neuron whose weights to set")
        parts, bias = chain[i]
        w = wview.matrix(parts).clone()
        values = []
        if k is not None:
            values.append(float(cmd["value"]))
            w[j, k] = values[-1]
        if "weights" in cmd:
            row = [float(v) for v in cmd["weights"]]
            if len(row) != w.shape[1]:
                raise CommandError(f"that neuron has {w.shape[1]} inputs, not {len(row)}")
            values += row
            w[j] = torch.tensor(row)
        if "bias" in cmd:
            if bias is None:
                raise CommandError("the neurons of this layer have no bias")
            values.append(float(cmd["bias"]))
        if not values:
            raise CommandError("give weights, a bias, or an input and its value")
        if not all(math.isfinite(v) for v in values):
            raise CommandError("weights must be finite numbers")
        with torch.no_grad():
            wview.write(parts, w)
            if "bias" in cmd:
                bias[j] = float(cmd["bias"])
        self._edits[layer.id] = {key: v.detach().cpu().clone() for key, v in net.state_dict().items()}
        return "Edit weights", None, {}

    def _op_scale_weights(self, doc, cmd):
        """A gain `factor` (any finite number: 0 silences, negative flips) on a `column` of neurons
        (0 the inputs, then each layer's outputs, the last the network's outputs) or one `neuron` in
        it: the weights (and biases) into it and the weights out of it. Within one gesture (a drag)
        the factor is from the weights the gesture began with, not on top of the last one."""
        layer, net = self._editable(doc, cmd)
        last = self._undo[-1] if self._undo else None
        gesture = self._applying_gesture
        if gesture is not None and last is not None and last.gesture == gesture and layer.id in last.before_weights:
            net.load_state_dict(last.before_weights[layer.id])  # where the drag began
        chain = wview.chain(net)
        if "column" not in cmd or "factor" not in cmd:
            raise CommandError("give the column to scale and the factor")
        column, factor = int(cmd["column"]), float(cmd["factor"])
        if not math.isfinite(factor):
            raise CommandError("the factor must be a finite number")
        if not 0 <= column <= len(chain):
            raise CommandError(f"the network has columns 0 (the inputs) to {len(chain)} (the outputs)")
        size = sum(p.shape[1] for p in chain[0][0]) if column == 0 else chain[column - 1][0][0].shape[0]
        j = cmd.get("neuron")
        if j is not None and not 0 <= int(j) < size:
            raise CommandError(f"that column has {size} neurons")
        rows = slice(None) if j is None else int(j)
        with torch.no_grad():
            if column > 0:  # what flows in
                parts, bias = chain[column - 1]
                w = wview.matrix(parts).clone()
                w[rows] *= factor
                wview.write(parts, w)
                if bias is not None:
                    bias[rows] *= factor
            if column < len(chain):  # and out
                parts, _ = chain[column]
                w = wview.matrix(parts).clone()
                w[:, rows] *= factor
                wview.write(parts, w)
        self._edits[layer.id] = {key: v.detach().cpu().clone() for key, v in net.state_dict().items()}
        return "Scale weights", None, {}

    def _op_reset_weights(self, doc, cmd):
        """Put back the weights `to` "seed" (as seeded; "start" too), "preset" (as a preset loaded them),
        "trained" (where training last stopped), "zero" or "original" (from before training):
        all of them, or one `layer`, `neuron` (its bias too; with `bias` true, its bias only) or `input`."""
        layer, net = self._editable(doc, cmd)
        to = cmd["to"]
        if to in ("seed", "start"):
            source = build_network(layer.net, "cpu").state_dict()
        elif to in ("preset", "trained"):
            source = self.ctx.nets.mark(self._layer_by_id(layer.id), to)
            if source is None:
                raise CommandError(f"this layer has no {to} weights to go back to")
        elif to == "original":
            source = self.ctx.nets.anchor(self._layer_by_id(layer.id))
            if source is None:
                raise CommandError("this layer has no original: it is kept when training starts")
        elif to == "zero":
            source = None
        else:
            raise CommandError(f"reset weights to 'seed', 'preset', 'trained', 'zero' or 'original', not {to!r}")
        chain = wview.chain(net)
        i, j, k = self._where(chain, cmd)
        only_bias = bool(cmd.get("bias"))
        if only_bias and (j is None or k is not None or chain[i][1] is None):
            raise CommandError("name a neuron that has a bias, and no input")
        with torch.inference_mode(False):
            other = CPPNNet(layer.net)
            if source is not None:
                other.load_state_dict(source)
        with torch.no_grad():
            if i is None and source is not None:
                net.load_state_dict(other.state_dict())  # every parameter, the Fourier waves too
            else:
                src = wview.chain(other)
                for n, (parts, bias) in enumerate(chain):
                    if i is not None and n != i:
                        continue
                    w, sw = wview.matrix(parts).clone(), wview.matrix(src[n][0])
                    sw = sw * 0 if source is None else sw
                    sb = None if bias is None else (src[n][1].detach() * 0 if source is None else src[n][1].detach())
                    if j is None:
                        w = sw.clone()
                        if bias is not None:
                            bias.copy_(sb)
                    elif only_bias:
                        bias[j] = sb[j]
                    elif k is None:
                        w[j] = sw[j]
                        if bias is not None:
                            bias[j] = sb[j]
                    else:
                        w[j, k] = sw[j, k]
                    wview.write(parts, w)
        self._edits[layer.id] = {key: v.detach().cpu().clone() for key, v in net.state_dict().items()}
        what = {"start": "Weights to seed", "seed": "Weights to seed", "preset": "Weights to preset", "trained": "Weights to trained", "zero": "Zero weights", "original": "Weights to original"}[to]
        return what, None, {}

    def _op_reseed(self, doc, cmd):
        layer = _find(doc, cmd["id"])
        if not isinstance(layer, CPPNLayer):
            raise CommandError("only CPPN layers have a seed")
        layer.net.seed = int(cmd["seed"])
        layer.z = seeded_z(layer.net.seed, layer.net.z_dim)
        return "New seed", None, {}

    def _op_set_z(self, doc, cmd):
        layer = _find(doc, cmd["id"])
        if not isinstance(layer, CPPNLayer):
            raise CommandError("only CPPN layers have a latent vector")
        layer.z = [float(v) for v in cmd["z"]]
        return "Change latent", None, {}

    def _op_set_mask(self, doc, cmd):
        layer, mask = _find(doc, cmd["id"]), cmd["mask"]
        if mask is None:
            layer.mask = None
            return "Remove mask", None, {}
        mask = dict(mask)
        if isinstance(layer, GroupLayer):
            mask.setdefault("linked", True)  # its mask moves with what it holds
        transform = Transform(**mask.pop("transform", {}))
        layer.mask = Mask(transform=transform, **mask)
        return "Set mask", None, {}

    def _op_set_mask_props(self, doc, cmd):
        layer = _find(doc, cmd["id"])
        if layer.mask is None:
            raise CommandError("this layer has no mask")
        props = dict(cmd["props"])
        was_linked, moved = layer.mask.linked, "transform" in props
        _merge(layer.mask.transform, props.pop("transform", {}))
        _merge(layer.mask, props)
        if layer.mask.linked != was_linked and not moved:
            # Linking (or letting go) must not move the mask: from here on it follows the layer, or
            # stops, starting from exactly where it is now.
            m, l = layer.mask.transform, layer_groups.mask_frame(layer)
            if not layer.mask.layer and (not invertible(l) if layer.mask.linked else not composes_exactly(l, m)):
                # a stretched, turned layer: no placement of this raster undoes it; redraw the mask as it looks
                aspect = doc.canvas.width_px / doc.canvas.height_px
                width, height = brush.blank_size(aspect)
                layer.mask.linked = was_linked
                with torch.no_grad():
                    shown = render_mask(layer, doc.canvas, canvas_region(doc.canvas, width, height), self.ctx, apply_invert=False)
                grey = (shown.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
                kept = layer.mask
                layer.mask = self._canvas_mask(doc, layer, grey, not was_linked, kept.fill)
                layer.mask.invert = kept.invert
            else:
                layer.mask.transform = compose(inverse(l), m) if layer.mask.linked else compose(l, m)
        return "Edit mask", None, {}

    def _op_add_pixels(self, doc, cmd):
        """A pixel layer: empty, transparent, the size of the canvas, to draw on with the brush."""
        width, height = brush.blank_size(doc.canvas.width_px / doc.canvas.height_px)
        asset = self.ctx.assets.add_array(np.zeros((height, width, 4), np.uint8))
        layer = new_image_layer(f"Pixels {len(doc.layers) + 1}", asset)
        layer.kind = "pixels"
        self._own_id(doc, layer, cmd)
        layer_groups.insert(doc, [layer], **self._slot_of(cmd))
        return "Add pixel layer", layer.id, {}

    def _op_paint(self, doc, cmd):
        """One brush stroke, in document coordinates, on a layer's mask, on an image layer's own pixels,
        or on the selection (`on="selection"`: no layer)."""
        layer = _find(doc, cmd["id"]) if cmd.get("on") != "selection" else None
        points = torch.tensor([[float(x), float(y)] for x, y in cmd["points"]][: brush.MAX_POINTS], dtype=torch.float32)
        size, feather, opacity = float(cmd["size"]), float(cmd.get("feather", 0.0)), float(cmd.get("opacity", 1.0))
        if len(points) == 0 or not all(math.isfinite(v) for v in (size, feather, opacity, float(points.abs().max()))) or size <= 0:
            raise CommandError("a brush stroke needs points and a size")
        opacity, erase = min(1.0, max(0.0, opacity)), bool(cmd.get("erase"))
        chosen = self._selection(cmd)
        assets, aspect = self.ctx.assets, doc.canvas.width_px / doc.canvas.height_px
        tip, flow, seed = None, 1.0, 0
        if cmd.get("tip") is not None:  # stamped dabs of a tip; without one, the original line brush
            try:
                tip = tips.tip_from_json(cmd["tip"])
                flow, seed = float(cmd.get("flow", 1.0)), int(cmd.get("seed", 0))
            except (TypeError, ValueError) as error:
                raise CommandError(f"a brush tip: {error}") from None
            if not math.isfinite(flow):
                raise CommandError("a brush stroke's flow is a number from 0 to 1")
            flow = min(1.0, max(0.0, flow))
        if layer is None:
            return self._paint_selection(doc, points, size, feather, opacity, erase, tip, flow, seed)
        # the tip's angle is on the canvas; a point a little way along it finds the angle on the raster
        turn = math.radians(tip.angle) if tip else 0.0
        ahead = points[:1] + 1e-3 * torch.tensor([[math.cos(turn), math.sin(turn)]], dtype=torch.float32)

        def to_pixels(xy: torch.Tensor, asset: str, *transforms, frame=None) -> tuple[list, float]:
            """Stroke points and radius in the pixels of `asset`, which sits under these transforms in `frame`."""
            nonlocal tip
            xy = torch.cat([xy, ahead])
            scale = 1.0
            for t in transforms:
                xy, scale = to_layer_space(xy, t), scale * t.scale
            w, h = assets.size(asset)
            fx0, fy0, fx1, fy1 = raster_frame(w, h, aspect, frame)
            px = torch.stack([(xy[:, 0] - fx0) / (fx1 - fx0) * w, (xy[:, 1] - fy0) / (fy1 - fy0) * h], dim=1).tolist()
            if tip is not None:
                (ax, ay), (bx, by) = px[0], px[-1]
                tip = dataclasses.replace(tip, angle=math.degrees(math.atan2(by - ay, bx - ax)))
            return px[:-1], size / 2 / scale * h / (fy1 - fy0)

        if cmd.get("on") == "layer":
            if not isinstance(layer, ImageLayer):
                raise CommandError(f"a {'group' if isinstance(layer, GroupLayer) else 'CPPN layer'} cannot be painted on directly: paint on its mask instead")
            if is_pixels(layer):
                # a pixel layer grows, in its own space, to reach the stroke; it stays where it is
                spread = size / 2 * (1.0 + 2.0 * (tip.scatter if tip else 0.0)) + 1e-3
                lo, hi = points.min(dim=0).values, points.max(dim=0).values
                rgba = self._reach(doc, layer, (float(lo[0]) - spread, float(lo[1]) - spread, float(hi[0]) + spread, float(hi[1]) + spread))
            else:
                rgba = self._own_pixels(layer)
            colour = parse_hex(cmd.get("colour") or "#ffffff")
            h, w = rgba.shape[:2]
            clip = self._stroke_clip(chosen, (h, w), aspect, (layer.transform,), layer.frame)
            placed = place_affine(layer.transform)
            if not layer.transform.uniform or not _square_pixels(raster_frame(w, h, aspect, layer.frame), w, h) or _shows_turn(tip, placed):
                # stretched or flipped, or a frame that is: a round dab on the canvas is an ellipse on the
                # raster, so the stroke is drawn on the canvas and read back through the layer's placement
                hit = self._stroke_through(placed, layer.frame, (h, w), aspect, points, size, feather, tip, flow, seed)
                layer.asset = assets.add_array(brush.paint_rgba(rgba, [], 0.0, feather, opacity, colour, erase, self.device, clip=clip, hit=hit or False), parent=layer.asset)
                return ("Erase" if erase else "Paint"), None, {}
            pixels, radius = to_pixels(points, layer.asset, layer.transform, frame=layer.frame)
            layer.asset = assets.add_array(brush.paint_rgba(rgba, pixels, radius, feather, opacity, colour, erase, self.device, tip, flow, seed, clip), parent=layer.asset)
            return ("Erase" if erase else "Paint"), None, {}

        spread = size / 2 * (1.0 + 2.0 * (tip.scatter if tip else 0.0)) + 1e-3
        lo, hi = points.min(dim=0).values, points.max(dim=0).values
        grey, transforms = self._mask_pixels(doc, layer, (float(lo[0]) - spread, float(lo[1]) - spread, float(hi[0]) + spread, float(hi[1]) + spread))
        mask = layer.mask
        clip = self._stroke_clip(chosen, grey.shape, aspect, transforms)
        value = 0.0 if erase else 1.0
        placed = _placed(transforms)
        if _similar(*transforms) and not _shows_turn(tip, placed):
            pixels, radius = to_pixels(points, mask.asset, *transforms)
            mask.asset = assets.add_array(brush.paint_grey(grey, pixels, radius, feather, opacity, value, self.device, tip, flow, seed, clip), parent=mask.asset)
        else:
            # a round dab on the canvas is an ellipse on a stretched mask's raster: drawn on the canvas, read back
            hit = self._stroke_through(placed, None, grey.shape, aspect, points, size, feather, tip, flow, seed)
            mask.asset = assets.add_array(brush.paint_grey(grey, [], 0.0, feather, opacity, value, self.device, clip=clip, hit=hit or False), parent=mask.asset)
        return "Paint mask", None, {}

    def _canvas_mask(self, doc, layer, grey: np.ndarray, linked: bool, fill: float) -> Mask:
        """A painted mask from `grey`, a raster covering the canvas, that looks the same: placed on
        the canvas whatever the layer's placement. When a linked mask cannot undo the layer's
        placement (stretched and turned), the raster is redrawn square to the layer's turn and
        large enough to cover the canvas, stretched back by the mask's own placement."""
        assets, aspect = self.ctx.assets, doc.canvas.width_px / doc.canvas.height_px
        l = layer_groups.mask_frame(layer)
        if not linked:
            return Mask(asset=assets.add_array(grey), transform=Transform(), channel="luma", linked=False, fill=fill)
        if invertible(l):
            return Mask(asset=assets.add_array(grey), transform=inverse(l), channel="luma", linked=True, fill=fill)
        c, s = abs(math.cos(l.rotation)), abs(math.sin(l.rotation))
        ex, ey = c * aspect + s, s * aspect + c  # the canvas's half extents, square to the turn
        long = brush.PAINT_LONG_SIDE
        width, height = (long, max(1, round(long * ey / ex))) if ex >= ey else (max(1, round(long * ex / ey)), long)
        hx, hy = image_extent(width, height, aspect)
        k = ex / hx
        # world = turn(l.rotation) * k: the mask's own placement takes the layer's stretch away
        cr, sr = math.cos(-l.rotation), math.sin(-l.rotation)
        dx, dy = -l.tx, -l.ty
        placed = Transform(tx=(cr * dx - sr * dy) / l.scale_x, ty=(sr * dx + cr * dy) / l.scale_y, scale_x=k / l.scale_x, scale_y=k / l.scale_y)
        world = place_affine(Transform(rotation=l.rotation, scale_x=k, scale_y=k))
        xs = (torch.arange(width, dtype=torch.float32) + 0.5) / width * 2 * hx - hx
        ys = (torch.arange(height, dtype=torch.float32) + 0.5) / height * 2 * hy - hy
        py, px = torch.meshgrid(ys, xs, indexing="ij")
        x = world[0] * px + world[2] * py + world[4]
        y = world[1] * px + world[3] * py + world[5]
        gh, gw = grey.shape
        chx, chy = image_extent(gw, gh, aspect)
        grid = torch.stack([x / chx, y / chy], dim=-1).unsqueeze(0)
        src = torch.from_numpy(grey.astype(np.float32) / 255.0)[None, None]
        out = torch.nn.functional.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
        if fill <= 0:
            out = torch.where((x.abs() > chx) | (y.abs() > chy), torch.zeros_like(out), out)
        sampled = (out.clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()
        return Mask(asset=assets.add_array(sampled), transform=placed, channel="luma", linked=True, fill=fill)

    def _mask_stays(self, doc, layer) -> None:
        """Before the layer's placement is drawn into its pixels (it goes back to the identity): its
        linked mask takes that placement on, so it stays where it is; redrawn on the canvas when the
        two together shear, which no placement holds."""
        mask = layer.mask
        if mask is None or not mask.linked:
            return
        if mask.layer or composes_exactly(layer.transform, mask.transform):
            mask.transform = compose(layer.transform, mask.transform)
            return
        aspect = doc.canvas.width_px / doc.canvas.height_px
        width, height = brush.blank_size(aspect)
        with torch.no_grad():
            shown = render_mask(layer, doc.canvas, canvas_region(doc.canvas, width, height), self.ctx, apply_invert=False)
        mask.asset = self.ctx.assets.add_array((shown.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy())
        mask.transform, mask.channel = Transform(), "luma"

    def _selection(self, cmd) -> dict | None:
        try:
            chosen = marquee.parse_selection(cmd.get("selection"))
        except marquee.SelectionError as e:
            raise CommandError(str(e)) from None
        for asset in marquee.pictures(chosen):
            if not self.ctx.assets.has(asset):
                raise CommandError(f"the selection's picture {asset} is not there")
        return chosen

    def _own_pixels(self, layer) -> np.ndarray:
        """An image layer's raster as uint8 RGBA (editing works in 8 bits)."""
        rgba = self.ctx.assets.image(layer.asset)
        if rgba.dtype != np.uint8:
            rgba = (rgba.astype(np.float32) / np.iinfo(rgba.dtype).max * 255.0).round().astype(np.uint8)
        return rgba

    def _reach(self, doc, layer, box) -> np.ndarray:
        """A pixel layer's pixels (uint8 RGBA), its raster first grown with clear pixels, in its own
        space and at its own pixel size, to reach the document box `box` [x0, y0, x1, y1] as far as it
        lies on the canvas. The layer keeps its place: only its frame (and asset) change. A raster
        that would grow past MAX_GROWN_PIXELS is first made coarser."""
        rgba = self._own_pixels(layer)
        aspect = doc.canvas.width_px / doc.canvas.height_px
        bx0, by0, bx1, by1 = max(box[0], -aspect), max(box[1], -1.0), min(box[2], aspect), min(box[3], 1.0)
        if bx1 <= bx0 or by1 <= by0:
            return rgba
        a, b, c, d, e, f = invert_affine(place_affine(layer.transform))
        xs = [a * x + c * y + e for x, y in ((bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1))]
        ys = [b * x + d * y + f for x, y in ((bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1))]
        lx0, ly0, lx1, ly1 = min(xs), min(ys), max(xs), max(ys)
        h, w = rgba.shape[:2]
        fx0, fy0, fx1, fy1 = raster_frame(w, h, aspect, layer.frame)

        def sides(w: int, h: int) -> tuple[int, int, int, int]:
            sx, sy = (fx1 - fx0) / w, (fy1 - fy0) / h
            # in whole blocks of GROW_STEP pixels: the raster's coarser (mip) levels keep their
            # grid, so what was there looks exactly as before, and a run of strokes grows it rarely
            out = lambda gap, step: -(-max(0, math.ceil(gap / step - 1e-6)) // GROW_STEP) * GROW_STEP  # noqa: E731
            return out(fx0 - lx0, sx), out(fy0 - ly0, sy), out(lx1 - fx1, sx), out(ly1 - fy1, sy)

        left, top, right, bottom = sides(w, h)
        if not (left or top or right or bottom):
            return rgba
        if (w + left + right) * (h + top + bottom) > MAX_GROWN_PIXELS:
            k = math.sqrt(MAX_GROWN_PIXELS / ((w + left + right) * (h + top + bottom)))
            rgba = _resized(rgba, max(1, int(w * k)), max(1, int(h * k)))
            h, w = rgba.shape[:2]
            left, top, right, bottom = sides(w, h)
        sx, sy = (fx1 - fx0) / w, (fy1 - fy0) / h
        grown = np.zeros((h + top + bottom, w + left + right, 4), np.uint8)
        grown[top:top + h, left:left + w] = rgba
        layer.frame = [fx0 - left * sx, fy0 - top * sy, fx1 + right * sx, fy1 + bottom * sy]
        layer.asset = self.ctx.assets.add_array(grown)
        return grown

    def _stroke_through(self, place, frame, shape, aspect, points, size, feather, tip, flow, seed):
        """A stroke's window on a raster in `frame` placed on the canvas by the affine `place`, and its
        coverage there, under any placement: drawn on a grid lined up with the canvas, as fine as the
        raster's pixels there, then read at each raster pixel's place on the canvas. None when it
        misses the raster."""
        h, w = shape
        fx0, fy0, fx1, fy1 = raster_frame(w, h, aspect, frame)
        a, b, c, d, e, f = place
        sx, sy = (fx1 - fx0) / w, (fy1 - fy0) / h
        pitch = max(min(math.hypot(a, b) * sx, math.hypot(c, d) * sy), 1e-6)
        radius = size / 2
        pad = radius * (1.0 + 2.0 * (tip.scatter if tip else 0.0)) + 2 * pitch
        pts = points.double().numpy()
        bx0, by0 = pts.min(axis=0) - pad
        bx1, by1 = pts.max(axis=0) + pad
        while math.ceil((bx1 - bx0) / pitch) * math.ceil((by1 - by0) / pitch) > MAX_GROWN_PIXELS:
            pitch *= 1.5
        gw, gh = math.ceil((bx1 - bx0) / pitch), math.ceil((by1 - by0) / pitch)
        hit = brush._coverage((gh, gw), ((pts - (bx0, by0)) / pitch).tolist(), radius / pitch, feather, self.device, tip, flow, seed)
        if hit is None:
            return None
        (wx0, wy0, wx1, wy1), cov = hit
        drawn = torch.zeros((1, 1, gh, gw), dtype=torch.float32, device=self.device)
        drawn[0, 0, wy0:wy1, wx0:wx1] = torch.from_numpy(np.ascontiguousarray(cov, np.float32)).to(self.device)
        # the raster pixels the stroke's box covers
        ia, ib, ic, id_, ie, if_ = invert_affine(place)
        corners = [(ia * x + ic * y + ie, ib * x + id_ * y + if_) for x, y in ((bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1))]
        rx0 = max(0, math.floor((min(x for x, _ in corners) - fx0) / sx))
        rx1 = min(w, math.ceil((max(x for x, _ in corners) - fx0) / sx))
        ry0 = max(0, math.floor((min(y for _, y in corners) - fy0) / sy))
        ry1 = min(h, math.ceil((max(y for _, y in corners) - fy0) / sy))
        if rx1 <= rx0 or ry1 <= ry0:
            return None
        lx = fx0 + (torch.arange(rx0, rx1, dtype=torch.float32, device=self.device) + 0.5) * sx
        ly = fy0 + (torch.arange(ry0, ry1, dtype=torch.float32, device=self.device) + 0.5) * sy
        gy, gx = torch.meshgrid(ly, lx, indexing="ij")
        dx, dy = a * gx + c * gy + e, b * gx + d * gy + f
        grid = torch.stack([(dx - bx0) / (gw * pitch) * 2 - 1, (dy - by0) / (gh * pitch) * 2 - 1], dim=-1)[None]
        got = torch.nn.functional.grid_sample(drawn, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
        return (rx0, ry0, rx1, ry1), got.clamp(0, 1).cpu().numpy()

    def _mask_pixels(self, doc, layer, box=None) -> tuple[np.ndarray, tuple]:
        """The layer's mask as a grey raster that reaches the document box `box` (the canvas when
        None) as far as it lies on the canvas, and the transforms it sits under. A painted mask
        grows in its own space and keeps all it had, also off the canvas; one that is missing, read
        from a layer, inverted or with alpha is made, or redrawn as it looks, covering the canvas."""
        assets, aspect = self.ctx.assets, doc.canvas.width_px / doc.canvas.height_px
        own = lambda m: (layer_groups.mask_frame(layer), m.transform) if m.linked else (m.transform,)  # noqa: E731
        grown = self._mask_reach(doc, layer, box or (-aspect, -1.0, aspect, 1.0))
        if grown is not None:
            return grown, own(layer.mask)
        mask = layer.mask
        width, height = brush.blank_size(aspect)
        if mask is None:
            grey, linked, fill = np.full((height, width), 255, np.uint8), True, 1.0  # a new mask moves with its layer
        else:
            with torch.no_grad():
                shown = render_mask(layer, doc.canvas, canvas_region(doc.canvas, width, height), self.ctx)
            grey, linked, fill = (shown.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy(), mask.linked, mask.fill
        layer.mask = self._canvas_mask(doc, layer, grey, linked, fill)
        return assets.image(layer.mask.asset)[..., 0], own(layer.mask)

    def _mask_reach(self, doc, layer, box) -> np.ndarray | None:
        """A painted mask's raster (uint8 grey), first grown in its own space with what lies past its
        edge (see Mask.fill) to reach the document box `box` as far as it lies on the canvas. Nothing
        moves: the mask's placement takes up the new size. None when the mask is not a plain painted
        raster (missing, read from a layer, inverted, with alpha) or cannot be grown in place."""
        assets, aspect = self.ctx.assets, doc.canvas.width_px / doc.canvas.height_px
        mask = layer.mask
        if mask is None or mask.layer or mask.invert or assets.has_alpha(mask.asset):
            return None
        grey = assets.image(mask.asset)[..., 0]
        if grey.dtype != np.uint8:
            grey = (grey.astype(np.float32) / np.iinfo(grey.dtype).max * 255.0).round().astype(np.uint8)
        placed = _placed((layer_groups.mask_frame(layer), mask.transform) if mask.linked else (mask.transform,))
        if abs(placed[0] * placed[3] - placed[1] * placed[2]) < 1e-12:
            return None
        bx0, by0, bx1, by1 = max(box[0], -aspect), max(box[1], -1.0), min(box[2], aspect), min(box[3], 1.0)
        if bx1 <= bx0 or by1 <= by0:
            return grey
        a, b, c, d, e, f = invert_affine(placed)
        corners = ((bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1))
        xs, ys = [a * x + c * y + e for x, y in corners], [b * x + d * y + f for x, y in corners]
        h, w = grey.shape
        fx0, fy0, fx1, fy1 = raster_frame(w, h, aspect)

        def sides(w: int, h: int) -> tuple[int, int, int, int]:
            sx, sy = (fx1 - fx0) / w, (fy1 - fy0) / h
            out = lambda gap, step: -(-max(0, math.ceil(gap / step - 1e-6)) // GROW_STEP) * GROW_STEP  # noqa: E731  (as _reach)
            return out(fx0 - min(xs), sx), out(fy0 - min(ys), sy), out(max(xs) - fx1, sx), out(max(ys) - fy1, sy)

        left, top, right, bottom = sides(w, h)
        if not (left or top or right or bottom):
            return grey
        if (w + left + right) * (h + top + bottom) > MAX_GROWN_PIXELS:
            k = math.sqrt(MAX_GROWN_PIXELS / ((w + left + right) * (h + top + bottom)))
            small = torch.nn.functional.interpolate(torch.from_numpy(grey).float()[None, None], size=(max(1, int(h * k)), max(1, int(w * k))), mode="area")
            grey = small[0, 0].round().clamp(0, 255).to(torch.uint8).numpy()
            h, w = grey.shape
            left, top, right, bottom = sides(w, h)
        s = (fx1 - fx0) / w
        grown = np.pad(grey, ((top, bottom), (left, right)), mode="edge") if mask.fill > 0 else np.pad(grey, ((top, bottom), (left, right)))
        # the grown raster, fitted in the canvas by itself, placed so its old pixels stay where they were
        hx, hy = image_extent(grown.shape[1], grown.shape[0], aspect)
        k = s / (2 * hx / grown.shape[1])
        adjust = Transform(tx=k * hx + fx0 - left * s, ty=k * hy + fy0 - top * s, scale_x=k, scale_y=k)
        if not composes_exactly(mask.transform, adjust):
            return None
        mask.transform = compose(mask.transform, adjust)
        mask.asset = assets.add_array(grown)
        return grown

    def _op_fill(self, doc, cmd):
        """Fill a layer's pixels, or its mask, with a colour or a gradient: all of it, or a selection."""
        layer, chosen, on = _find(doc, cmd["id"]), self._selection(cmd), cmd.get("on", "layer")
        try:
            fill = {"gradient": marquee.parse_gradient(cmd["gradient"])} if cmd.get("gradient") is not None else {"colour": parse_hex_alpha(cmd.get("colour") or "#ffffff")}
            opacity = min(1.0, max(0.0, float(cmd.get("opacity", 1.0))))
        except (ValueError, TypeError) as e:
            raise CommandError(f"a fill: {e}") from None
        aspect = doc.canvas.width_px / doc.canvas.height_px
        if on == "mask":
            grey, transforms = self._mask_pixels(doc, layer, marquee.bounds(chosen) if chosen else None)
            h, w = grey.shape
            colours = marquee.fill_colours(fill, w, h, aspect, transforms, self.device)
            cover = self._canvas_cover(chosen, w, h, aspect, transforms)
            layer.mask.asset = self.ctx.assets.add_array(marquee.fill_grey(grey, colours, cover, opacity), parent=layer.mask.asset)
            return "Fill mask", None, {}
        if not is_pixels(layer):
            raise CommandError(f"{layer.name} is a live layer: Rasterize it first, or fill a new layer above")
        # the raster grows, in its own space, to reach all the fill covers on the canvas; the layer stays put
        rgba = self._reach(doc, layer, (marquee.bounds(chosen) if chosen else None) or (-math.inf, -math.inf, math.inf, math.inf))
        h, w = rgba.shape[:2]
        colours = marquee.fill_colours(fill, w, h, aspect, (layer.transform,), self.device, layer.frame)
        layer.asset = self.ctx.assets.add_array(marquee.fill_rgba(rgba, colours, self._on_canvas(chosen, layer, w, h, aspect), opacity), parent=layer.asset)
        return "Fill", None, {}

    def _op_clear(self, doc, cmd):
        """Delete inside a selection: clears a layer's pixels, or hides that part of its mask (always, for
        a layer with no pixels of its own: a CPPN, text, an imported image), so a live layer stays live."""
        layer, chosen, on = _find(doc, cmd["id"]), self._selection(cmd), cmd.get("on", "layer")
        if chosen is None:
            raise CommandError("clearing needs a selection")
        aspect = doc.canvas.width_px / doc.canvas.height_px
        live = not is_pixels(layer)
        if on == "mask" or live:  # a live layer has no pixels to remove: it is hidden there by its mask
            grey, transforms = self._mask_pixels(doc, layer, marquee.bounds(chosen))
            cover = self._canvas_cover(chosen, grey.shape[1], grey.shape[0], aspect, transforms)
            layer.mask.asset = self.ctx.assets.add_array(marquee.clear_grey(grey, cover), parent=layer.mask.asset)
            return "Clear mask", None, {}
        # on the layer's own raster, where it is: a clear never needs more pixels (as a fill may), so a
        # moved layer keeps its place, and what hangs off the canvas stays
        rgba = self._own_pixels(layer)
        layer.asset = self.ctx.assets.add_array(marquee.clear_rgba(rgba, self._on_canvas(chosen, layer, rgba.shape[1], rgba.shape[0], aspect)), parent=layer.asset)
        return "Clear", None, {}

    def _on_canvas(self, chosen, layer, w: int, h: int, aspect: float) -> np.ndarray:
        """How much of each pixel of a layer's raster a fill or a clear takes: the selection (all, without
        one) as far as it is on the canvas. Pixels of a moved layer that hang off the canvas are never
        touched, as in Photoshop, where the canvas is everything there is to select."""
        return self._canvas_cover(chosen, w, h, aspect, (layer.transform,), layer.frame)

    def _canvas_cover(self, chosen, w: int, h: int, aspect: float, transforms, frame=None) -> np.ndarray:
        """How much of each pixel of a raster under `transforms` lies in the selection (all, without
        one) and on the canvas."""
        canvas = {"shape": "rect", "box": [-aspect, -1.0, aspect, 1.0]}
        cover = marquee.coverage(canvas, w, h, aspect, transforms, self.device, frame)
        if chosen is not None:
            cover = cover * marquee.coverage(chosen, w, h, aspect, transforms, self.device, frame, self.ctx.assets)
        return cover

    def _stroke_clip(self, chosen, shape, aspect: float, transforms, frame=None):
        """What a brush stroke may take of a raster under `transforms`, as a function of the stroke's
        window: the canvas (a brush stops at its edge, as in Photoshop) and the selection, if any."""
        h, w = shape
        canvas = {"shape": "rect", "box": [-aspect, -1.0, aspect, 1.0]}

        def clip(window):
            cover = marquee.coverage_in(canvas, w, h, aspect, transforms, window, self.device, frame)
            if chosen is not None:
                cover = cover * marquee.coverage_in(chosen, w, h, aspect, transforms, window, self.device, frame, self.ctx.assets)
            return cover

        return clip

    @staticmethod
    def _own_id(doc, layer, cmd) -> None:
        """A command may name the layer it makes, so later commands in a batch can refer to it."""
        wanted = cmd.get("id")
        if wanted is None:
            return
        if not isinstance(wanted, str) or not wanted or any(l.id == wanted for l in doc.layers):
            raise CommandError(f"layer id {wanted!r} is empty or already used")
        layer.id = wanted

    def _op_add_cppn(self, doc, cmd):
        preset = cmd.get("preset", "default")
        if preset not in PRESETS:
            raise CommandError(f"unknown preset {preset!r}")
        layer = new_cppn_layer(f"Layer {len(doc.layers) + 1}", self._seed(cmd.get("seed")), widths=list(PRESETS[preset]))
        self._own_id(doc, layer, cmd)
        layer_groups.insert(doc, [layer], **self._slot_of(cmd))
        return "Add layer", layer.id, {}

    def _op_add_image(self, doc, cmd):
        layer = new_image_layer(f"Image {len(doc.layers) + 1}", cmd["asset"])
        self._own_id(doc, layer, cmd)
        layer_groups.insert(doc, [layer], **self._slot_of(cmd))
        return "Add image", layer.id, {}

    @staticmethod
    def _single(doc, cmd) -> Layer:
        """The layer a command turns into pixels, which a group cannot be and stay one."""
        layer = _find(doc, cmd["id"])
        if isinstance(layer, GroupLayer):
            raise CommandError(f"{layer.name!r} is a group: merge it to make it a layer of pixels")
        return layer

    def _op_rasterize_layer(self, doc, cmd):
        """A live layer (a CPPN, an imported image) as pixels covering the canvas at its full
        resolution, which the brush can paint. It looks the same: its transform is drawn into the
        pixels, and a mask that moved with it stays where it is. Everything else stays."""
        layer = self._single(doc, cmd)
        if is_pixels(layer):
            raise CommandError(f"layer {layer.name!r} is already a layer of pixels")
        doc.layers[doc.layers.index(layer)] = self._rasterized(doc, layer, self._drawn(doc, layer))
        return "Rasterize layer", None, {}

    def _op_apply_mask(self, doc, cmd):
        """Freeze the layer's mask into its pixels' alpha and remove it; the picture does not change.
        A layer of pixels or an image keeps its pixels where they are (moved, turned, off the canvas
        and all), its mask read at each of them; any other live layer is rasterized first, as
        Rasterize does. Effects stay live."""
        layer = self._single(doc, cmd)
        if layer.mask is None:
            raise CommandError("this layer has no mask")
        canvas = doc.canvas
        aspect = canvas.width_px / canvas.height_px
        with torch.no_grad():
            if isinstance(layer, ImageLayer):
                # the mask read at each of the raster's own pixels, wherever the layer sits
                w, h = self.ctx.assets.size(layer.asset)
                rgba = self.ctx.assets.image(layer.asset)
                rgba = rgba.astype(np.float32) / (np.iinfo(rgba.dtype).max if rgba.dtype != np.float32 else 1.0)
                fx0, fy0, fx1, fy1 = raster_frame(w, h, aspect, layer.frame)
                at = marquee.doc_coords(w, h, aspect, (layer.transform,), 1, self.device, layer.frame)
                pitch = (fy1 - fy0) / h * layer.transform.scale
                if layer.mask.layer:
                    mask = self._layer_mask_at(layer, canvas, at, pitch)
                else:
                    mask = render_mask(layer, canvas, None, self.ctx, at=(at, pitch))
                rgba[..., 3] *= mask.cpu().numpy()
                layer.kind = "pixels"
                layer.asset = self.ctx.assets.add_array((rgba.clip(0, 1) * 255).round().astype(np.uint8))
                layer.mask = None
                return "Apply mask", None, {}
            region = canvas_region(canvas, canvas.width_px, canvas.height_px)
            rgba = self._drawn(doc, layer).clone()
            rgba[..., 3] = rgba[..., 3] * render_mask(layer, canvas, region, self.ctx)
            pixels = self._rasterized(doc, layer, rgba)
        pixels.mask = None
        doc.layers[doc.layers.index(layer)] = pixels
        return "Apply mask", None, {}

    def _layer_mask_at(self, layer, canvas, at: torch.Tensor, pitch: float) -> torch.Tensor:
        """A mask read from a layer, at the document points `at` (H, W, 2) about `pitch` apart: drawn
        over the box around them (no finer than the points, at most 4096 across), then read there."""
        x, y = at[..., 0], at[..., 1]
        x0, x1, y0, y1 = float(x.min()), float(x.max()), float(y.min()), float(y.max())
        x0, x1, y0, y1 = x0 - pitch, x1 + pitch, y0 - pitch, y1 + pitch
        step = max(pitch, max(x1 - x0, y1 - y0) / 4096)
        width, height = max(2, math.ceil((x1 - x0) / step)), max(2, math.ceil((y1 - y0) / step))
        drawn = render_mask(layer, canvas, Region(x0, y0, x1, y1, width, height), self.ctx)
        grid = torch.stack([(x - x0) / (x1 - x0) * 2 - 1, (y - y0) / (y1 - y0) * 2 - 1], dim=-1)[None].to(drawn.device)
        return torch.nn.functional.grid_sample(drawn[None, None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]

    def _op_apply_effects(self, doc, cmd):
        """Bake the layer's effects into pixels covering the canvas, as Rasterize
        does. The mask, opacity, blend and clip stay as they are, so the picture does not change."""
        layer = self._single(doc, cmd)
        if not effect_registry.active_effects(layer):
            raise CommandError("no effects to apply")
        canvas = doc.canvas
        region = canvas_region(canvas, canvas.width_px, canvas.height_px)
        unmasked = dataclasses.replace(layer, mask=None)  # the mask is applied again on top of the pixels
        rgba = layer_rgba(unmasked, canvas, region, self.ctx, bake_opacity=False)
        pixels = self._rasterized(doc, layer, rgba)
        pixels.effects, pixels.effects_on, pixels.effect_scale = [], True, 1.0
        doc.layers[doc.layers.index(layer)] = pixels
        return "Apply effects", None, {}

    def _drawn(self, doc: Document, layer: Layer) -> torch.Tensor:
        """The layer's own pixels over the whole canvas at full resolution, before effects and mask."""
        canvas = doc.canvas
        return render_layer(layer, canvas, canvas_region(canvas, canvas.width_px, canvas.height_px), self.ctx)

    def _rasterized(self, doc: Document, layer: Layer, rgba: torch.Tensor) -> ImageLayer:
        """The image layer that holds `rgba` (the layer drawn over the canvas) in the layer's place."""
        asset = self.ctx.assets.add_array((rgba.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy())
        self._mask_stays(doc, layer)
        mask = layer.mask
        pixels = ImageLayer(
            id=layer.id, name=layer.name, asset=asset, visible=layer.visible, opacity=layer.opacity, blend=layer.blend,
            transform=Transform(), mask=mask, target=layer.target, kind="pixels", clip=layer.clip,
            effects=[effect_registry.rebase_params(e, layer.transform) for e in layer.effects], effects_on=layer.effects_on, effect_scale=layer.effect_scale, group=layer.group,
        )
        return pixels

    def _op_remove_layer(self, doc, cmd):
        """Delete a layer; a group with all it holds."""
        layer = _find(doc, cmd["id"])
        layer_groups.remove(doc, layer)
        return ("Delete group" if isinstance(layer, GroupLayer) else "Delete layer"), None, {}

    def _op_duplicate_layer(self, doc, cmd):
        return self._duplicate(doc, [cmd])

    def _op_duplicate_layers(self, doc, cmd):
        """Several layers at once, so that what they read of each other is read of the copies."""
        if not cmd["copies"]:
            raise CommandError("no layers to duplicate")
        return self._duplicate(doc, cmd["copies"])

    def _duplicate(self, doc, wanted: list[dict]):
        """`wanted`: {id, copy?, above?, members?} each, made in turn, so one may go above an earlier copy."""
        made, copy_from = {}, {}  # `made`: every layer copied, those in groups too -> its copy
        for each in wanted:
            source = _find(doc, each["id"])
            order = layer_groups.Order(doc.layers)
            named = {**(each.get("members") or {}), **({source.id: each["copy"]} if each.get("copy") is not None else {})}
            new = set(made.values())  # a copy already put in this group is not copied along
            copies = {l.id: self._copy_of(doc, l, named.get(l.id)) for l in order.block(source) if l.id not in new or l is source}
            dup = copies[source.id]
            dup.name = f"{source.name} copy"  # in a copied group the layers keep their names, as in Photoshop
            if layer_groups.is_lowest(doc, source):
                dup.clip = False  # a flag left on the bottom layer: the copy would be clipped to it
            for l in copies.values():
                l.group = copies[l.group].id if l.group in copies else l.group
            layer_groups.insert(doc, [dup], [l for l in copies.values() if l is not dup], above=each.get("above") or source.id)
            made |= {i: l.id for i, l in copies.items()}
            self._copies.append(dup.id)
            copy_from |= {l.id: i for i, l in copies.items() if isinstance(l, CPPNLayer)}
        _read_copies([_find(doc, i) for i in made.values()], made)
        one = "Duplicate group" if isinstance(dup, GroupLayer) else "Duplicate layer"
        return (one if len(wanted) == 1 else "Duplicate layers"), dup.id, copy_from

    def _copy_of(self, doc, source: Layer, name: str | None) -> Layer:
        """A copy of one layer, not yet in the document, with the id `name` if given; its weights' past is noted."""
        dup = copy.deepcopy(source)
        dup.id = new_id()
        self._own_id(doc, dup, {"id": name})
        original = self.ctx.nets.anchor(source) if isinstance(source, CPPNLayer) else None
        if original is not None:
            self._originals[dup.id] = original
        self._keep_training()
        training = self.ctx.nets.training(source) if isinstance(source, CPPNLayer) else None
        if training is not None:
            self._trainings[dup.id] = training
        if isinstance(source, CPPNLayer):
            self._copied_marks[dup.id] = self.ctx.nets.marks(source.id)
        return dup

    def copy_layers(self, layer_ids: list[str]) -> int:
        """Remember these layers as they are now, for `paste_layers`: settings, weights, the kept
        original, training settings and mask; a group with all it holds. Returns how many were copied, a
        group being one; when none of the ids is a layer, what was copied before is kept."""
        copied = []
        self._keep_training()
        order = layer_groups.Order(self.doc.layers)
        picked = order.roots(layer_ids)  # in stack order, however they were picked
        for layer in [l for p in picked for l in order.block(p)]:
            net = isinstance(layer, CPPNLayer)
            original = self.ctx.nets.anchor(layer) if net else None
            images = {a: self.ctx.assets.path(a) for a in referenced_assets(Document(self.doc.canvas, [layer]))}
            training = copy.deepcopy(self.ctx.nets.training(layer)) if net else None
            marks = {k: (sig, {n: t.clone() for n, t in s.items()}) for k, (sig, s) in self.ctx.nets.marks(layer.id).items()} if net else {}
            kept = copy.deepcopy(layer)
            if any(layer is p for p in picked):
                kept.group = ""
                kept.clip = kept.clip and not layer_groups.is_lowest(self.doc, layer)  # the bottom layer is clipped to nothing
            copied.append(_Copied(kept, self._clone_state(layer) if net else None, {k: v.clone() for k, v in original.items()} if original else None, training, images, marks))
        if copied:
            self._clipboard = copied
        return len(picked)

    def copy_pixels(self, layer_id: str, selection, on: str = "layer", merged: bool = False) -> int:
        """Remember the pixels inside `selection`, for `paste_layers`: the layer as it looks (its
        effects and mask, not its opacity), its mask as grey (`on="mask"`), or with `merged` all
        that shows. At the canvas's resolution, trimmed to what is there. Returns 1; raises when
        nothing is selected or there is nothing there, keeping what was copied before."""
        layer = _find(self.doc, layer_id)
        chosen = self._selection({"selection": selection})
        if chosen is None:
            raise CommandError("copying pixels needs a selection")
        canvas = self.doc.canvas
        width, height, aspect = canvas.width_px, canvas.height_px, canvas.width_px / canvas.height_px
        box = marquee.bounds(chosen)
        px0, py0, px1, py1 = 0, 0, width, height
        if box is not None:  # the pixels the selection's box touches, on the canvas
            to_x = lambda x: (x + aspect) / (2 * aspect) * width  # noqa: E731
            to_y = lambda y: (y + 1.0) / 2.0 * height  # noqa: E731
            px0, px1 = max(0, math.floor(to_x(box[0]))), min(width, math.ceil(to_x(box[2])))
            py0, py1 = max(0, math.floor(to_y(box[1]))), min(height, math.ceil(to_y(box[3])))
        if px1 <= px0 or py1 <= py0:
            raise CommandError("nothing to copy: the selection is off the canvas")
        window = (px0, py0, px1 - px0, py1 - py0)
        cover = torch.from_numpy(marquee.window_coverage(chosen, width, height, aspect, window, self.device, self.ctx.assets))
        region = subregion(canvas_region(canvas), *window)
        self._keep_training()
        with torch.no_grad():
            if merged:
                rgba, name = composite_region(self.doc, region, self.ctx), "Merged"
            elif on == "mask":
                grey = render_mask(layer, canvas, region, self.ctx)
                grey = torch.ones(region.height, region.width, device=self.ctx.device) if grey is None else grey
                rgba, name = torch.stack([grey, grey, grey, torch.ones_like(grey)], dim=-1), f"{layer.name} mask"
            else:
                rgba, name = layer_rgba(layer, canvas, region, self.ctx, bake_opacity=False), layer.name
        rgba = rgba.detach().float().cpu().clone()
        rgba[..., 3] *= cover
        pixels = (rgba.clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()
        rows, cols = np.nonzero(pixels[..., 3].any(axis=1))[0], np.nonzero(pixels[..., 3].any(axis=0))[0]
        if not len(rows):
            raise CommandError(f"nothing to copy: the selected area of {name} is empty")
        (r0, r1), (c0, c1) = (int(rows[0]), int(rows[-1]) + 1), (int(cols[0]), int(cols[-1]) + 1)
        pixels = np.ascontiguousarray(pixels[r0:r1, c0:c1])
        x0, x1 = -aspect + (px0 + c0) / width * 2 * aspect, -aspect + (px0 + c1) / width * 2 * aspect
        y0, y1 = -1.0 + (py0 + r0) / height * 2.0, -1.0 + (py0 + r1) / height * 2.0
        self._clipboard = _CopiedPixels(pixels, ((x0 + x1) / 2, (y0 + y1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2), name)
        return 1

    def _paste_pixels(self, doc, slot: dict):
        """A new layer of pixels holding what `copy_pixels` remembered, where it was."""
        item = self._clipboard
        h, w = item.rgba.shape[:2]
        ex, _ = image_extent(w, h, doc.canvas.width_px / doc.canvas.height_px)
        layer = new_image_layer(f"{item.name} copy" if item.name != "Merged" else "Merged", self.ctx.assets.add_array(item.rgba))
        layer.kind = "pixels"
        layer.transform = Transform(tx=item.centre[0], ty=item.centre[1], scale=item.half[0] / ex)
        layer_groups.insert(doc, [layer], **slot)
        return "Paste", layer.id, {}

    def _op_paste_layers(self, doc, cmd):
        """Add what `copy_layers` remembered as new layers, above the layer `above` (default: on top, in
        `group` if given)."""
        if not self._clipboard:
            raise CommandError("nothing to paste: copy a layer first (Ctrl+C)")
        if isinstance(self._clipboard, _CopiedPixels):
            return self._paste_pixels(doc, self._slot_of(cmd))
        weights = {}
        pasted = {}  # original id -> the pasted layer
        for item in self._clipboard:
            for asset, path in item.images.items():
                if asset not in self.ctx.assets.ids():  # copied in another project
                    if not path.is_file():
                        raise CommandError("an image this layer uses is no longer there, so it cannot be pasted")
                    self.ctx.assets.add_file(path, asset)
            layer = copy.deepcopy(item.layer)
            layer.id = new_id()
            if not layer.group:
                layer.name = f"{item.layer.name} copy"
            pasted[item.layer.id] = layer
            if item.weights is not None:
                weights[layer.id] = item.weights
            if item.original is not None:
                self._originals[layer.id] = item.original
            if item.training is not None:
                self._trainings[layer.id] = item.training
            if item.marks:
                self._copied_marks[layer.id] = item.marks
        for layer in pasted.values():
            layer.group = pasted[layer.group].id if layer.group else ""
        _read_copies(list(pasted.values()), {i: layer.id for i, layer in pasted.items()})
        roots = [l for l in pasted.values() if not l.group]
        layer_groups.insert(doc, roots, [l for l in pasted.values() if l.group], **self._slot_of(cmd))
        one = "Paste group" if isinstance(roots[-1], GroupLayer) else "Paste layer"
        return (one if len(roots) == 1 else "Paste layers"), roots[-1].id, weights

    def _op_move_layer(self, doc, cmd):
        layer_groups.move_to(doc, _find(doc, cmd["id"]), int(cmd["index"]))
        return "Reorder layers", None, {}

    def _op_set_selection(self, doc, cmd):
        """Set the marquee's selection (None drops it). `label` names the undo step: "New selection",
        "Add to selection", "Subtract from selection", "Deselect", "Invert selection", ..."""
        label = cmd.get("label", "Select")
        if not isinstance(label, str) or not label or len(label) > 40:
            raise CommandError("label must be a short piece of text")
        doc.selection = self._one_picture(doc, self._selection(cmd))
        return label, None, {}

    def _op_set_canvas(self, doc, cmd):
        """Change the canvas. `layers` says what happens to what is on it when its size changes:
        "fit" (default) scales the whole arrangement to fit the new canvas, "keep" leaves every
        layer the size in pixels it was: about the centre, or with `offset` [x, y] where the new canvas's
        top left lies on the old one, in whole pixels, so that its edges move and the art does not."""
        old = (doc.canvas.width_px, doc.canvas.height_px)
        self._adopt_painted(doc)
        mode = cmd.get("layers", "fit")
        if mode not in ("fit", "keep"):
            raise CommandError(f"layers must be fit or keep, got {mode!r}")
        offset = cmd.get("offset")
        if offset is not None:
            if mode != "keep":
                raise CommandError('an offset goes with layers: "keep"')
            if not isinstance(offset, (list, tuple)) or len(offset) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v != int(v) for v in offset):
                raise CommandError("offset must be two whole numbers of pixels, [x, y]")
        for key, value in cmd["props"].items():
            if key not in ("width_px", "height_px", "dpi", "background"):
                raise CommandError(f"unknown canvas property {key!r}")
            setattr(doc.canvas, key, int(value) if key in ("width_px", "height_px") else value)
        new = (doc.canvas.width_px, doc.canvas.height_px)
        if min(new) >= 1 and (new != old or offset is not None):
            self._replace_layers(doc, old, new, min(new[0] / old[0], new[1] / old[1]) if mode == "fit" else 1.0, offset)
        return "Change canvas", None, {}

    def _replace_layers(self, doc, old: tuple[int, int], new: tuple[int, int], zoom: float, offset=None) -> None:
        """Re-place every layer and mask for a canvas that went from `old` to `new` pixels, so the
        arrangement is the old one magnified `zoom` times about the centre. With `offset`, the new canvas's
        top left on the old one in pixels, it stays where it is under the canvas instead.

        Placements are in units of half the canvas height, and an image is fitted to the canvas
        before its own scale applies, so both have to be corrected or everything would shift."""
        k = zoom * old[1] / new[1]  # an old document unit in new document units
        a0, a1 = old[0] / old[1], new[0] / new[1]
        # and where the old middle comes to lie
        sx, sy = [(old[n] - new[n] - 2 * offset[n]) / new[1] for n in (0, 1)] if offset is not None else (0.0, 0.0)
        still = abs(k - 1.0) < 1e-12 and sx == sy == 0.0 and abs(a0 - a1) < 1e-12

        def refit(asset: str) -> float:  # how much smaller the canvas fit now draws this image
            w, h = self.ctx.assets.size(asset)
            return image_extent(w, h, a0)[0] / image_extent(w, h, a1)[0]

        for layer in doc.layers:
            # (a raster with its own frame is measured in the layer's units, not fitted to the canvas)
            e = refit(layer.asset) if isinstance(layer, ImageLayer) and layer.frame is None else 1.0
            if isinstance(layer, TextLayer):
                e = new[1] / old[1]  # type is measured in canvas pixels, not in units of the canvas
            t = layer.transform
            before = t.scale
            t.tx, t.ty, t.scale = t.tx * k + sx, t.ty * k + sy, t.scale * k * e
            # effect sizes are shares of the canvas's short side times the layer's scale: kept what they were beside the art
            if layer.effects:
                layer.effect_scale *= zoom * min(old) * before / (min(new) * t.scale)
                if abs(layer.effect_scale - 1.0) < 1e-9:
                    layer.effect_scale = 1.0
                self._refit_points(layer, e)
            if isinstance(layer, CPPNLayer):
                for i in layer.net.image_inputs:
                    if not still and (i.layer or i.fit or abs(a0 - a1) > 1e-12):
                        aspect, scale, x, y = i.fit or (a0, 1.0, 0.0, 0.0)
                        i.fit = [aspect, scale * k, x * k + sx, y * k + sy]
                if layer.train is not None:
                    layer.train.drawn_patches = [[[x * k + sx, y * k + sy] for x, y in patch] for patch in layer.train.drawn_patches]
            if layer.mask is not None and not layer.mask.layer:  # a mask made from a layer follows that layer
                m, em = layer.mask.transform, refit(layer.mask.asset)
                if layer.mask.linked and not isinstance(layer, GroupLayer):  # placed inside the layer, whose own units changed by 1 / e
                    m.tx, m.ty, m.scale = m.tx / e, m.ty / e, m.scale * em / e
                else:
                    m.tx, m.ty, m.scale = m.tx * k + sx, m.ty * k + sy, m.scale * k * em
        if doc.selection is not None and not still:
            doc.selection = marquee.placed(doc.selection, k, sx, sy)
        ox, oy = doc.canvas.origin or (0.0, 0.0)
        origin = [ox * k + sx, oy * k + sy]
        doc.canvas.origin = origin if max(map(abs, origin)) > 1e-12 else None
        x0, y0, x1, y1 = doc.canvas.reach or (-a0, -1.0, a0, 1.0)
# as far on every side of the art's middle as the canvas now goes on the other: a Mirror reflects what was let in, too
        hx, hy = a1 + abs(origin[0]), 1.0 + abs(origin[1])
        reach = [min(x0 * k + sx, origin[0] - hx, -a1), min(y0 * k + sy, origin[1] - hy, -1.0), max(x1 * k + sx, origin[0] + hx, a1), max(y1 * k + sy, origin[1] + hy, 1.0)]
        doc.canvas.reach = reach if max(abs(v - edge) for v, edge in zip(reach, (-a1, -1.0, a1, 1.0))) > 1e-9 else None

    @staticmethod
    def _refit_points(layer, units: float) -> None:
        """Keep the points of a layer's effects where they are in it, its own space's unit now being `units` times as large."""
        for effect in layer.effects:
            mod = effect_registry.effects().get(effect.kind)
            for p in mod.SPEC.params if mod is not None else ():
                if p.unit == "point" and abs(units - 1.0) > 1e-9 and p.name in effect.params:
                    effect.params[p.name] = [float(v) / units for v in effect.params[p.name]]

    def surroundings(self, box: tuple[int, int, int, int], width: int, height: int, should_cancel=None) -> np.ndarray:
        """(height, width, 4) uint8, straight alpha: what the canvas would show if it were `box` [x, y, width,
        height] of itself, in pixels: the art past its edges, for reframing. The document is left as it is."""
        x, y, w, h = box
        doc = copy.deepcopy(self.doc)
        self._op_set_canvas(doc, {"props": {"width_px": w, "height_px": h}, "layers": "keep", "offset": [x, y]})
        with torch.no_grad():
            rgba = composite_region(doc, canvas_region(doc.canvas, width, height), of_doc(self.ctx, doc), should_cancel)
            if doc.canvas.background:
                rgba = flatten(rgba, doc.canvas.background)
                rgba = torch.cat([rgba[..., :3], torch.ones_like(rgba[..., :1])], dim=-1)
        return (rgba.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()

    # ------------------------------------------------------------------ files

    def place_example(self, kind: str, above: str | None = None) -> str:
        """Add an effect's example scene above the layer `above` (or on top), as one undo step.
        Returns the id of the layer whose effect the example is about."""
        try:
            if kind not in effect_registry.effects():
                raise ImportError(kind)
            module = importlib.import_module(f"cppn_studio.effects.{kind}.example")
        except ImportError as e:
            raise CommandError(f"there is no example for {kind!r}") from e
        commands = module.example(self.doc, above, lambda data, name: self.import_asset(data, name)["id"])
        self.apply_all(commands)
        for cmd in commands:
            if cmd["op"] == "add_effect" and cmd["kind"] == kind:
                return cmd["id"]  # the layer that has it
        raise CommandError(f"the {kind} example has no {kind} effect")

    def import_asset(self, data: bytes, name: str) -> dict:
        known = set(self.ctx.assets.ids())
        asset_id = self.ctx.assets.add_bytes(data, Path(name).suffix or ".png")
        try:
            width, height = self.ctx.assets.size(asset_id)
        except Exception as e:
            if asset_id not in known:
                self.ctx.assets.remove(asset_id)
            raise CommandError(f"{name} could not be read as an image") from e
        return {"id": asset_id, "width": width, "height": height, "hasAlpha": self.ctx.assets.has_alpha(asset_id)}

    def new(self, width: int, height: int, dpi: float, background: str | None = None) -> None:
        self.train_stop()
        self.trainer = None
        self.train_events.clear()
        self.events_version += 1
        doc = Document(Canvas(int(width), int(height), float(dpi), background), [new_cppn_layer("Layer 1", self._seed(None))])
        try:
            validate(doc)
        except DocumentError as e:
            raise CommandError(str(e)) from e
        self.doc = doc
        self.ctx = RenderContext(
            self.device, self.ctx.assets, NetRegistry(self.device), self.ctx.chunk_px, find_layer=self.find_layer, picture_key=self.picture_key, doc=lambda: self.doc
        )
        self.path = None
        self._weights_version.clear()
        self.new_history()

    def open(self, path: Path) -> None:
        self.train_stop()
        self.trainer = None
        self.train_events.clear()
        self.events_version += 1
        self._projects_opened += 1
        doc, nets, assets = load_project(Path(path), self.device, self.workdir / f"project-{self._projects_opened}")
        self.doc = doc
        self.ctx = RenderContext(self.device, assets, nets, self.ctx.chunk_px, find_layer=self.find_layer, picture_key=self.picture_key, doc=lambda: self.doc)
        self._read_events()
        self._adopt_painted(doc)
        # a project file with fill layers opens with them as layers of pixels
        doc.layers = [self._rasterized(doc, l, self._drawn(doc, l)) if isinstance(l, FillLayer) else l for l in doc.layers]
        self.path = Path(path)
        # keep versions moving forward so keys never repeat an earlier document's
        self._weights_version = {l.id: self._weights_version.get(l.id, 0) + 1 for l in doc.layers}
        self.new_history(f"Open {self.path.name}", "open")

    def _adopt_painted(self, doc: Document) -> None:
        """Recognise masks and layers painted in an earlier version, which did not mark them.

        A painted mask goes on past the edge of its raster (`fill` 1) and a pixel layer can grow to
        cover the canvas; without the marks, a canvas change leaves such a mask hiding everything
        outside the old canvas. The app's own rasters are told by their size and format."""
        assets = self.ctx.assets
        for layer in doc.layers:
            m = layer.mask
            if m is not None and not m.layer and m.fill == 0.0 and m.channel == "luma" and max(assets.size(m.asset)) == brush.PAINT_LONG_SIDE and not assets.has_alpha(m.asset):
                m.fill = 1.0
            # named as an earlier version named the layers it made to paint on ("Paint 2")
            if isinstance(layer, ImageLayer) and layer.kind == "image" and max(assets.size(layer.asset)) == brush.PAINT_LONG_SIDE and assets.has_alpha(layer.asset) and layer.name.startswith("Paint"):
                layer.kind = "pixels"

    def save(self, path: Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise CommandError("this project has not been saved yet; choose where to save it")
        with self._run_so_far():  # a run in progress is saved as far as it has got
            save_project(target, self.doc, self.ctx.nets, self.ctx.assets, thumb=thumbnail(self.doc, self.ctx))
        self.path = target
        self.dirty = False
        self._discard_recovery()
        return target

    # --------------------------------------------------------------- recovery

    @property
    def _recovery_file(self) -> Path:
        return self.home / "recovery" / "recovery.cppn"

    def _read_recovery_meta(self) -> dict | None:
        try:
            meta = json.loads(self._recovery_file.with_suffix(".json").read_text())
        except (OSError, ValueError):
            return None
        return meta if self._recovery_file.is_file() else None

    def _discard_recovery(self) -> None:
        self._recovery_file.unlink(missing_ok=True)
        self._recovery_file.with_suffix(".json").unlink(missing_ok=True)

    def autosave(self) -> Path | None:
        """Write the recovery file if there are unsaved changes (never over an unanswered recovery)."""
        if not self.dirty or self._recovery is not None:
            return None
        with self._run_so_far():
            save_project(self._recovery_file, self.doc, self.ctx.nets, self.ctx.assets)
        meta = {
            "name": self.path.name if self.path else "Untitled",
            "path": str(self.path) if self.path else None,
            "savedAt": datetime.now().isoformat(timespec="seconds"),
        }
        self._recovery_file.with_suffix(".json").write_text(json.dumps(meta))
        return self._recovery_file

    def end(self) -> None:
        """The app is closing normally: this run's autosave is no longer needed. A recovery from an
        earlier crash that the user has not answered yet is kept."""
        if self._recovery is None:
            self._discard_recovery()

    def recover(self, accept: bool) -> None:
        meta, self._recovery = self._recovery, None
        if accept and meta is not None:
            # The file is kept until the next save or autosave replaces it: if restoring is what
            # crashes the app, the work must still be there on the next launch.
            self.open(self._recovery_file)
            self.path = Path(meta["path"]) if meta.get("path") else None
            self._base.label = f"Recover {meta['name']}"
            self.dirty = True
        else:
            self._discard_recovery()
