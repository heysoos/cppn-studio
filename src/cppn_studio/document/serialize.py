"""JSON <-> Document, schema versioning and validation."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import warnings

from ..color import parse_hex, parse_hex_alpha
from ..net import expr
from . import groups as layer_groups
from .model import (
    BLEND_MODE_NAMES,
    Canvas,
    CPPNLayer,
    Document,
    Effect,
    FILL_STYLES,
    FillLayer,
    GroupLayer,
    IMAGE_KINDS,
    ImageInputSpec,
    ImageLayer,
    Layer,
    Mask,
    PASS_THROUGH,
    STROKE_POSITIONS,
    TEXT_ALIGNS,
    TEXT_SCRIPTS,
    TextLayer,
    NetworkSpec,
    Objective,
    TrainSpec,
    Transform,
)

# 2: CPPN layers carry training settings (`train`) and `trained_steps`.
# 3: network inputs are expressions (`inputs`, `normalize_inputs`) instead of x/y/r switches and warps.
# 4: a layer's colour settings (`adjust`) are effects: Invert, Tone curve, Hue / saturation (document/colour.py).
# 5: transparency is a switch (`alpha`) on any colour model; output "rgba" is "rgb" with alpha. Gradient
#    outputs gain `gradient_loop` and `gradient_space`; "oklab" is a colour model.
# 6: adjustment effects (Brightness / contrast, Colour balance, Levels, Hue / saturation, Tone curve)
#    default to no change, and Edges keeps the layer under its lines: older effects keep the
#    defaults they were made with (LEGACY_EFFECT_DEFAULTS).
# 7: text layers (kind "text").
# 8: a transform's scale_x and scale_y (stretch and flip) in place of one scale.
SCHEMA_VERSION = 9  # 9: pixel layers are kind "pixels" (were kind "image" marked `"paint": true`)

# Features with a schema of their own: a document is written with a number above SCHEMA_VERSION only
# when it uses one, so an older version still opens every file it can read and refuses the others.
# To add a feature: a test for it on the document's JSON and the next number, in NEEDS_SCHEMA; and
# leave its field out of the JSON while it is empty, in _leave_out_empty.


def _has_weight_groups(data: dict) -> bool:
    return any("init_groups" in layer.get("net", {}) for layer in data["layers"])


def _has_pixel_selection(data: dict) -> bool:
    chosen = data.get("selection")
    return bool(chosen) and any(part["shape"] == "pixels" for part in [chosen, *chosen.get("more", ())])


def _has_groups(data: dict) -> bool:
    return any(layer["kind"] == "group" for layer in data["layers"])


def _has_map_goal(data: dict) -> bool:
    return any("map_from" in goal for layer in data["layers"] for goal in (layer.get("train") or {}).get("objectives", ()))


def _has_mix(data: dict) -> bool:
    return any("mix_pixels" in goal for layer in data["layers"] for goal in (layer.get("train") or {}).get("objectives", ()))


def _has_optimiser(data: dict) -> bool:
    return any(train.get("optimizer") in NEW_OPTIMISERS or any(name in train for name in OPTIMISER_DEFAULTS) for train in ((layer.get("train") or {}) for layer in data["layers"]))


def _has_repeat_direction(data: dict) -> bool:
    for effect in (e for layer in data["layers"] for e in layer["effects"] if e["kind"] == "repeat" and isinstance(e["params"], dict)):
        p = effect["params"]
        width = p.get("size", 0.5)
        if p.get("direction", "Both") != "Both" or p.get("height", width) != width:
            return True
    return False


def _has_evenlab(data: dict) -> bool:
    return any("evenlab" in (net.get("output"), net.get("gradient_space")) for net in (layer.get("net") or {} for layer in data["layers"]))


def _has_reframed(data: dict) -> bool:
    return "origin" in data["canvas"] or "reach" in data["canvas"] or any("effect_scale" in layer for layer in data["layers"]) or any("fit" in i for layer in data["layers"] for i in (layer.get("net") or {}).get("image_inputs", ()))


def _has_regulariser(data: dict) -> bool:
    return any(goal["kind"] in REGULARISERS for layer in data["layers"] for goal in (layer.get("train") or {}).get("objectives", ()))


NEW_OPTIMISERS = ("muon", "madam", "langevin")
OPTIMISER_DEFAULTS = {
    f.name: f.default
    for f in dataclasses.fields(TrainSpec)
    if f.name in ("adam_momentum", "sgd_momentum", "muon_momentum", "temperature", "weight_constraint", "constraint_strength")
}

NEEDS_SCHEMA = (
    (10, _has_weight_groups),  # 10: groups of weights drawn their own way
    (11, _has_pixel_selection),  # 11: a selection made of pixels
    (12, _has_groups),  # 12: groups of layers (kind "group", and each layer's `group`)
    (13, _has_map_goal),  # 13: training goals of kind "map" (and their settings, map_from and the rest)
    (14, _has_mix),  # 14: an image goal's mix of pixels, gradient and Laplacian (mix_pixels and the rest)
    (15, _has_optimiser),  # 15: the optimisers Muon, Madam and Langevin, optimiser settings, weight constraints
    (16, _has_repeat_direction),  # 16: Repeat in one direction, or with tiles that are not square
    (17, _has_evenlab),  # 17: the Evenlab output, and palettes mixed in Evenlab
    (18, _has_reframed),  # 18: what a reframed canvas keeps (Canvas.origin and .reach, a layer's effect_scale, ImageInputSpec.fit)
    (19, _has_regulariser),  # 19: goals that act on the network (REGULARISERS)
)
NEWEST_SCHEMA = max(SCHEMA_VERSION, *(schema for schema, _ in NEEDS_SCHEMA))


MAP_DEFAULTS = {f.name: f.default for f in dataclasses.fields(Objective) if f.name.startswith("map_")}
MIX_DEFAULTS = {f.name: f.default for f in dataclasses.fields(Objective) if f.name.startswith("mix_")}


def _leave_out_empty(data: dict) -> None:
    for name in ("origin", "reach"):
        if data["canvas"][name] is None:
            del data["canvas"][name]
    for i in (i for layer in data["layers"] for i in (layer.get("net") or {}).get("image_inputs", ())):
        if i["fit"] is None:
            del i["fit"]
    for layer in data["layers"]:
        if "net" in layer and not layer["net"]["init_groups"]:
            del layer["net"]["init_groups"]
        if not layer["group"]:
            del layer["group"]
        if layer["effect_scale"] == 1.0:
            del layer["effect_scale"]
        for name, value in OPTIMISER_DEFAULTS.items():
            if layer.get("train") and layer["train"][name] == value:
                del layer["train"][name]
        for goal in (layer.get("train") or {}).get("objectives", ()):
            if goal["kind"] != "map" and all(goal[name] == value for name, value in MAP_DEFAULTS.items()):
                for name in MAP_DEFAULTS:
                    del goal[name]
            if all(goal[name] == value for name, value in MIX_DEFAULTS.items()):
                for name in MIX_DEFAULTS:
                    del goal[name]


ACTIVATIONS = ("tanh", "sine", "mfn")
FOURIER_MODES = ("classic", "gaussian", "uniform", "grid", "octaves")  # as in net/cppn.py
INITS = ("classic", "normal", "orthogonal", "student_t", "sparse", "xavier", "kaiming")  # as in net/cppn.py
WEIGHT_GROUPS = ("inputs", "latent", "hidden", "biases", "readout")  # NetworkSpec.init_groups; see net/groups.py
GROUP_FIELDS = ("dist", "spread", "per", "nu", "k")
GROUP_DISTS = ("uniform", "normal", "student_t", "sparse", "orthogonal")
BIAS_DISTS = GROUP_DISTS[:3]  # the other two need a matrix
GROUP_PER = ("none", "in", "avg")
MAX_SPREAD = 1e6
NU_RANGE = (0.01, 1e6)
MAX_K = 1_000_000
LAYER_ACTIVATIONS = ("none", "tanh", "sin", "cos", "abs", "sigmoid", "gauss", "gabor", "finer")
OUTPUTS = ("rgb", "mono", "hsv", "oklab", "evenlab")
GRADIENT_SPACES = ("rgb", "oklab", "evenlab")
MASK_CHANNELS = ("alpha", "luma", "r", "g", "b")
IMAGE_INPUT_CHANNELS = ("grey", "rgb", "rgba")
REGULARISERS = ("range", "smooth", "l1", "l2", "neurons", "wiring")  # as in train/regularise.py
OBJECTIVE_KINDS = ("image", "style", "spectral", "anchor", "map", *REGULARISERS)
MAP_FEATURES = ("brightness", "colour", "saturation", "a", "edges", "detail", "r", "g", "b")
OBJECTIVE_SOURCES = {
    "image": ("image", "layers", "layer", "original", "vignette"),
    "style": ("image", "layers", "layer", "original"),
    "spectral": ("image", "layers", "layer", "original"),
    "map": ("image", "layers", "layer", "original"),
}
IMAGE_METRICS = ("mse", "luma", "ssim")
FITS = ("cover", "contain", "stretch")
MAX_OBJECTIVES = 16
TRAIN_RESOLUTION = (64, 512)
TRAIN_SAMPLING = ("grid", "area", "scatter", "patches")
TRAIN_PATCHES = (1, 64)  # how many
TRAIN_PATCH_SIZE = (16, 256)  # pixels along a side
TRAIN_PATCH_SHARE = (0.02, 1.0)  # of the canvas's short side
MAX_DRAWN_PATCHES = 32
MAX_DRAWN_POINTS = 512  # points along the outline of one drawn patch
MAX_TRAIN_POINTS = 1 << 22


class DocumentError(ValueError):
    pass


class ProjectVersionError(DocumentError):
    pass


def doc_to_json(doc: Document, indent: int | None = None) -> str:
    """The document as JSON. `indent` lays it out for people, which is many times slower to write."""
    data = {"schema": SCHEMA_VERSION, **dataclasses.asdict(doc)}
    _leave_out_empty(data)
    data["schema"] = max([SCHEMA_VERSION, *(schema for schema, needed in NEEDS_SCHEMA if needed(data))])
    return json.dumps(data, indent=indent)


def _mask(d: dict | None) -> Mask | None:
    if d is None:
        return None
    return Mask(**{**d, "transform": Transform(**d["transform"])})


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _legacy_inputs(d: dict) -> list[str]:
    """Schema 1-2 inputs (x/y/r switches, then warps) as the same expressions, in the same order."""
    inputs = [name for name in ("x", "y", "r") if d.pop(f"use_{name}", True)]
    for warp in d.pop("warps", []):
        source, fn = warp["source"], warp["fn"]
        inputs.append(f"abs({source})" if fn == "abs" else f"{fn}({_number(warp.get('frequency', 1.0))}*{source})")
    return inputs


def _net(d: dict) -> NetworkSpec:
    d = dict(d)
    if "inputs" not in d:
        d["inputs"] = _legacy_inputs(d)
    d.setdefault("first_omega0", 30.0)  # older files: the previous default
    if d.get("output") == "rgba":  # before schema 5 transparency was an output of its own
        d["output"], d["alpha"] = "rgb", True
    return NetworkSpec(
        **{
            **d,
            "inputs": [str(s) for s in d["inputs"]],
            "activations": [str(a) for a in d.get("activations", [])],
            "image_inputs": [ImageInputSpec(**i) for i in d["image_inputs"]],
            "gradient": [(float(pos), str(colour)) for pos, colour in d["gradient"]],
        }
    )


# Training settings added after files were first saved, as they were before: an old file trains as
# it did. New documents take TrainSpec's own defaults.
LEGACY_TRAIN = {"warmup": 0, "schedule": "step", "clip_norm": 0.0, "first_lr": 1.0, "sampling": "grid"}
# Keys older files may carry that no setting reads, dropped on load. "text" goals (a prompt) were
# never trained and are dropped too.
RETIRED_TRAIN = ("patch_zoom", "freeze_fraction", "scope", "snapshot_every")
RETIRED_GOAL = ("prompt", "z_batch", "novelty")


def train_spec(d: dict | None) -> TrainSpec | None:
    if d is None:
        return None
    d = {**LEGACY_TRAIN, **{k: v for k, v in d.items() if k not in RETIRED_TRAIN}}
    goals = [{k: v for k, v in o.items() if k not in RETIRED_GOAL} for o in d.get("objectives", []) if o.get("kind") != "text"]
    return TrainSpec(**{**d, "objectives": [Objective(**o) for o in goals]})


def fold_freeze_readout(spec: TrainSpec, net: NetworkSpec) -> None:
    """Older files' "Keep the colour layer fixed" (trainable "freeze_readout") as a frozen Out column
    in spec.rates, so one setting says whether the colour layer trains."""
    if spec.trainable != "freeze_readout":
        return
    from ..net.weights import chain_sizes

    out = len(chain_sizes(net)) - 1
    rates = [dict(r) for r in spec.rates if not (isinstance(r, dict) and (r.get("column"), r.get("neuron"), r.get("input")) == (out, None, None))]
    old = next((r for r in spec.rates if isinstance(r, dict) and (r.get("column"), r.get("neuron"), r.get("input")) == (out, None, None)), None)
    rates.append({"column": out, "neuron": None, "input": None, "scale": float(old["scale"]) if old else 1.0, "frozen": True})
    spec.rates = rates
    spec.trainable = "all"


_EFFECT_FIELDS = ("id", "kind", "enabled", "params")

_T = 1 / 3
# Effect defaults before schema 6, by kind: an effect saved then without these settings took them.
LEGACY_EFFECT_DEFAULTS = {
    "brightness_contrast": {"brightness": 0.15, "contrast": 0.35},
    "colour_balance": {"shadows": "#6680b3", "midtones": "#808080", "highlights": "#b39966"},
    "levels": {"black": 0.08, "white": 0.92, "midtones": 1.3},
    "hue_saturation": {"saturation": 0.5},
    "tone_curve": {
        "curves": {"all": {"points": [[0.0, 0.0, _T, _T, 0.72, 0.72], [0.25, 0.18, _T, _T, 1.28, 1.28], [0.75, 0.82, _T, _T, 1.28, 1.28], [1.0, 1.0, _T, _T, 0.72, 0.72]]}}
    },
    "edges": {"keep": "lines"},
}


def _legacy_effect_defaults(d: dict) -> dict:
    """A layer (a dict) saved before schema 6, its effects given the old defaults they were drawn with."""
    effects = d.get("effects")
    if not isinstance(effects, list):
        return d
    out = []
    for e in effects:
        old = LEGACY_EFFECT_DEFAULTS.get(e.get("kind")) if isinstance(e, dict) else None
        if old is not None and isinstance(e.get("params", {}), dict):
            e = {**e, "params": {**copy.deepcopy(old), **e.get("params", {})}}
        out.append(e)
    return {**d, "effects": out}


def _effects(raw) -> list[Effect]:
    # only the fields this version knows: a file from a newer one may carry more
    if not isinstance(raw, list) or not all(isinstance(e, dict) for e in raw):
        raise DocumentError("effects must be a list of objects")
    return [_repaired(Effect(**{k: e[k] for k in _EFFECT_FIELDS if k in e})) for e in raw]


def _repaired(effect: Effect) -> Effect:
    """A saved effect whose known params hold bad values gets their defaults back, with a warning,
    so the file opens and renders. Unknown kinds and unknown param names are kept as they are."""
    from ..effects.base import check_param
    from ..effects.registry import effects

    mod = effects().get(effect.kind) if isinstance(effect.kind, str) else None
    if mod is None or not isinstance(effect.params, dict):
        return effect
    params = dict(effect.params)
    for p in mod.SPEC.params:
        if p.name not in params:
            continue
        try:
            check_param(p, params[p.name])
        except ValueError as e:
            params[p.name] = list(p.default) if isinstance(p.default, tuple) else p.default
            warnings.warn(f"effect {effect.id!r} ({effect.kind}): {e}; using the default", stacklevel=2)
    return dataclasses.replace(effect, params=params)


def _layer(d: dict, schema: int = SCHEMA_VERSION) -> Layer:
    from .colour import migrate_layer

    d = {k: v for k, v in d.items() if k != "mask_below"}  # a `mask_below` key in a file is dropped: clipping is the layer's `clip` setting
    try:
        d = migrate_layer(d)  # colour settings from before schema 4 become effects
    except ValueError as e:
        raise DocumentError(f"colour settings: {e}") from e
    if schema < 6:
        d = _legacy_effect_defaults(d)
    common = {
        **d,
        "transform": Transform(**d["transform"]),
        "mask": _mask(d["mask"]),
        "effects": _effects(d.get("effects", [])),
    }
    if d["kind"] == "group":
        return GroupLayer(**common)
    if d["kind"] == "cppn":
        net = _net(d["net"])
        train = train_spec(d.get("train"))
        if train is not None:
            fold_freeze_readout(train, net)
        return CPPNLayer(**{**common, "net": net, "train": train})
    if d["kind"] in ("image", "paint"):
        # before schema 9 a pixel layer (then a "paint layer") was an image layer marked `paint`
        common.pop("paint", None)
        if d.get("paint") or d["kind"] == "paint":
            common["kind"] = "pixels"
    if common["kind"] in IMAGE_KINDS:
        frame = d.get("frame")
        return ImageLayer(**{**common, "frame": [float(v) for v in frame] if isinstance(frame, (list, tuple)) and _finite(*frame) else frame})
    if d["kind"] == "fill":
        return FillLayer(**{**common, "stops": [(float(pos), str(colour)) for pos, colour in d["stops"]]})
    if d["kind"] == "text":
        return TextLayer(**common)
    raise DocumentError(f"unknown layer kind {d['kind']!r}")


def doc_from_json(text: str) -> Document:
    data = json.loads(text)
    schema = data.get("schema")
    if not isinstance(schema, int):
        raise DocumentError("document has no schema version")
    if schema > NEWEST_SCHEMA:
        raise ProjectVersionError(
            f"document schema {schema} is newer than this version of CPPN Studio supports ({NEWEST_SCHEMA})"
        )
    try:
        return Document(canvas=Canvas(**data["canvas"]), layers=[_layer(d, schema) for d in data["layers"]], selection=_selection(data.get("selection")))
    except (KeyError, TypeError) as e:
        raise DocumentError(f"malformed document: {e}") from e


def _selection(data) -> dict | None:
    """The document's selection, or none: a damaged one is dropped, not the whole document."""
    from ..paint.selection import SelectionError, parse_selection  # paint reads the document model

    try:
        return parse_selection(data)
    except SelectionError:
        return None


MAX_TEXT = 100_000  # characters in one text layer
TEXT_SIZE = (0.01, 10_000.0)  # points
TEXT_SCALE = (0.01, 10.0)


def _validate_text(layer: TextLayer, fail) -> None:
    if not isinstance(layer.text, str) or len(layer.text) > MAX_TEXT:
        fail(f"text must be a string of at most {MAX_TEXT} characters")
    if not isinstance(layer.font, str) or not layer.font.strip() or not isinstance(layer.style, str):
        fail("a text layer needs a font family and style")
    if not _finite(layer.size) or not TEXT_SIZE[0] <= layer.size <= TEXT_SIZE[1]:
        fail(f"type size must be between {TEXT_SIZE[0]} and {TEXT_SIZE[1]} points")
    if layer.leading is not None and (not _finite(layer.leading) or not 0 < layer.leading <= 10 * TEXT_SIZE[1]):
        fail("leading must be auto (null) or a size in points greater than 0")
    if not _finite(layer.tracking) or not -1000 <= layer.tracking <= 10_000:
        fail("tracking must be between -1000 and 10000 thousandths of an em")
    if not _finite(layer.baseline) or abs(layer.baseline) > 10 * TEXT_SIZE[1]:
        fail("baseline shift must be a number of points")
    for name in ("hscale", "vscale"):
        v = getattr(layer, name)
        if not _finite(v) or not TEXT_SCALE[0] <= v <= TEXT_SCALE[1]:
            fail(f"{name} must be between {TEXT_SCALE[0]} and {TEXT_SCALE[1]}")
    if not _finite(layer.stroke_width) or not 0 <= layer.stroke_width <= 1000:
        fail("stroke width must be between 0 and 1000 pixels")
    if layer.align not in TEXT_ALIGNS:
        fail(f"align must be one of {TEXT_ALIGNS}, got {layer.align!r}")
    if layer.script not in TEXT_SCRIPTS:
        fail(f"script must be one of {TEXT_SCRIPTS}, got {layer.script!r}")
    if layer.stroke_position not in STROKE_POSITIONS:
        fail(f"stroke position must be one of {STROKE_POSITIONS}, got {layer.stroke_position!r}")
    for name in ("kerning", "caps", "bold", "italic", "underline", "named"):
        if not isinstance(getattr(layer, name), bool):
            fail(f"{name} must be true or false")
    if layer.box is not None:
        if not isinstance(layer.box, (list, tuple)) or len(layer.box) != 2 or not _finite(*layer.box) or min(layer.box) <= 0:
            fail("a text box is [width, height] in pixels, both greater than 0")
    try:
        parse_hex_alpha(layer.color)
        parse_hex_alpha(layer.stroke_color)
    except (ValueError, TypeError) as e:
        fail(str(e))


def _validate_fill(layer: FillLayer, fail) -> None:
    if layer.fill not in FILL_STYLES:
        fail(f"fill must be one of {FILL_STYLES}, got {layer.fill!r}")
    if len(layer.stops) < 2:
        fail("a gradient needs at least 2 colours")
    try:
        parse_hex_alpha(layer.color)
        for pos, colour in layer.stops:
            parse_hex_alpha(colour)
            if not _finite(pos) or not 0.0 <= pos <= 1.0:
                fail("gradient positions must be between 0 and 1")
    except (ValueError, TypeError) as e:
        fail(str(e))


def referenced_assets(doc: Document) -> set[str]:
    from ..paint.selection import pictures  # paint reads the document model

    ids: set[str] = set(pictures(doc.selection))
    for layer in doc.layers:
        if layer.mask is not None and not layer.mask.layer:
            ids.add(layer.mask.asset)
        if isinstance(layer, ImageLayer):
            ids.add(layer.asset)
        elif isinstance(layer, CPPNLayer):
            ids.update(i.asset for i in layer.net.image_inputs if not i.layer)
            if layer.train is not None:
                ids.update(o.asset for o in layer.train.objectives if o.asset)
    return ids


# Sizes beyond these exhaust memory long before they make a better picture.
MAX_WIDTH, MAX_DEPTH, MAX_Z_DIM = 4096, 32, 256


def _finite(*values) -> bool:
    try:
        return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)
    except OverflowError:  # a whole number too large to be a float
        return False


def _validate_transform(t: Transform, what: str, fail) -> None:
    if not _finite(t.scale_x, t.scale_y) or t.scale_x == 0 or t.scale_y == 0:
        fail(f"{what} scale must be a number other than 0 (negative flips)")
    if not _finite(t.tx, t.ty, t.rotation):
        fail(f"{what} position and rotation must be finite numbers")


def _validate_groups(groups, fail) -> None:
    if not isinstance(groups, dict) or any(g not in WEIGHT_GROUPS for g in groups):
        fail(f"init_groups must be an object whose keys are among {WEIGHT_GROUPS}")
    for name, e in groups.items():
        if not isinstance(e, dict) or set(e) != set(GROUP_FIELDS):
            fail(f"init_groups: {name} needs exactly {', '.join(GROUP_FIELDS)}")
        dists = BIAS_DISTS if name == "biases" else GROUP_DISTS
        if e["dist"] not in dists:
            fail(f"init_groups: {name}'s dist must be one of {dists}, got {e['dist']!r}")
        if e["per"] not in GROUP_PER:
            fail(f"init_groups: {name}'s per must be one of {GROUP_PER}, got {e['per']!r}")
        if not _finite(e["spread"]) or not 0 <= e["spread"] <= MAX_SPREAD:
            fail(f"init_groups: {name}'s spread must be a number from 0 to {MAX_SPREAD:g}")
        # the draw's own nu and k are filled in for every group: their size counts only where they are used
        nu_ok = _finite(e["nu"]) and (NU_RANGE[0] <= e["nu"] <= NU_RANGE[1] if e["dist"] == "student_t" else e["nu"] > 0)
        if not nu_ok:
            fail(f"init_groups: {name}'s nu must be a number from {NU_RANGE[0]:g} to {NU_RANGE[1]:g}")
        if not _whole(e["k"], 1) or (e["dist"] == "sparse" and e["k"] > MAX_K):
            fail(f"init_groups: {name}'s k must be a whole number from 1 to {MAX_K}")


def check_groups(groups) -> None:
    """Raise DocumentError on init_groups that a network cannot be drawn from."""

    def fail(message: str) -> None:
        raise DocumentError(message)

    _validate_groups(groups, fail)


def _validate_net(spec: NetworkSpec, z: list[float], fail) -> None:
    if not spec.widths or any(not isinstance(w, int) or isinstance(w, bool) or w < 1 for w in spec.widths):
        fail("widths must be a non-empty list of positive whole numbers")
    if len(spec.widths) > MAX_DEPTH or max(spec.widths) > MAX_WIDTH:
        fail(f"a network can have at most {MAX_DEPTH} layers of at most {MAX_WIDTH} units")
    if isinstance(spec.z_dim, int) and spec.z_dim > MAX_Z_DIM:
        fail(f"the latent can have at most {MAX_Z_DIM} dimensions")
    if isinstance(spec.fourier_dim, int) and spec.fourier_dim > MAX_WIDTH:
        fail(f"fourier_dim can be at most {MAX_WIDTH}")
    if spec.activation not in ACTIVATIONS:
        fail(f"activation must be one of {ACTIVATIONS}, got {spec.activation!r}")
    if spec.output not in OUTPUTS:
        fail(f"output must be one of {OUTPUTS}, got {spec.output!r}")
    for name in ("alpha", "gradient_loop"):
        if not isinstance(getattr(spec, name), bool):
            fail(f"{name} must be true or false")
    if spec.gradient_space not in GRADIENT_SPACES:
        fail(f"gradient_space must be one of {GRADIENT_SPACES}, got {spec.gradient_space!r}")
    if spec.fourier and spec.activation in ("sine", "mfn"):
        fail(f"fourier features cannot be combined with the {spec.activation} activation")
    if spec.fourier and (not isinstance(spec.fourier_dim, int) or spec.fourier_dim < 1):
        fail("fourier_dim must be a whole number of at least 1")
    if spec.fourier and (not _finite(spec.fourier_scale) or spec.fourier_scale <= 0):
        fail("fourier_scale must be a number greater than 0")
    if spec.fourier_mode not in FOURIER_MODES:
        fail(f"fourier_mode must be one of {FOURIER_MODES}, got {spec.fourier_mode!r}")
    if spec.init not in INITS:
        fail(f"init must be one of {INITS}, got {spec.init!r}")
    if not _finite(spec.init_weight, spec.init_bias, spec.init_nu) or spec.init_weight <= 0 or spec.init_bias < 0 or spec.init_nu <= 0:
        fail("init_weight and init_nu must be numbers greater than 0, init_bias at least 0")
    if not isinstance(spec.init_k, int) or isinstance(spec.init_k, bool) or spec.init_k < 1:
        fail("init_k must be a whole number of at least 1")
    _validate_groups(spec.init_groups, fail)
    if spec.activation in ("sine", "mfn") and (
        not _finite(spec.first_omega0, spec.hidden_omega0) or spec.first_omega0 <= 0 or spec.hidden_omega0 <= 0
    ):
        fail("omega values must be numbers greater than 0")
    if any(not _finite(i.gain) for i in spec.image_inputs):
        fail("image input gains must be finite numbers")
    for i in spec.image_inputs:
        if i.channels not in IMAGE_INPUT_CHANNELS:
            fail(f"an image input's channels must be one of {IMAGE_INPUT_CHANNELS}, got {i.channels!r}")
        if not i.layer and not i.asset:
            fail("an image input needs an image or a layer to be made from")
        if i.fit is not None and (not isinstance(i.fit, (list, tuple)) or len(i.fit) != 4 or not _finite(*i.fit) or i.fit[0] <= 0 or i.fit[1] <= 0):
            fail("an image input's fit must be [aspect, scale, x, y], with aspect and scale above 0")
    if not isinstance(spec.activations, list) or any(a not in LAYER_ACTIVATIONS for a in spec.activations):
        fail(f"each layer's activation must be one of {LAYER_ACTIVATIONS}")
    if len(spec.activations) > MAX_DEPTH:
        fail(f"at most {MAX_DEPTH} layer activations")
    if not isinstance(spec.inputs, list) or not all(isinstance(s, str) for s in spec.inputs):
        fail("inputs must be a list of expressions")
    if not spec.inputs and not spec.image_inputs:
        fail("the network needs at least one input")
    if len(spec.inputs) > expr.MAX_INPUTS:
        fail(f"at most {expr.MAX_INPUTS} input expressions")
    for i, source in enumerate(spec.inputs):
        problem = expr.check(source)
        if problem:
            fail(f"input {i + 1} ({source!r}): {problem}")
    if not _finite(spec.coord_scale) or spec.coord_scale <= 0:
        fail("coord_scale must be a number greater than 0")
    if not _finite(spec.z_scale):
        fail("z_scale must be a finite number")
    if not isinstance(spec.z_dim, int) or spec.z_dim < 1:
        fail("z_dim must be a whole number of at least 1")
    elif len(z) != spec.z_dim:
        fail(f"z has {len(z)} values but z_dim is {spec.z_dim}")
    elif not _finite(*z):
        fail("z values must be finite numbers")
    if len(spec.gradient) < 2:
        fail("gradient needs at least 2 stops")
    for pos, colour in spec.gradient:
        if not _finite(pos) or not 0 <= pos <= 1:
            fail(f"gradient positions must be from 0 to 1, got {pos!r}")
        try:
            parse_hex(colour)
        except ValueError as e:
            fail(f"gradient {e}")


def _whole(value, at_least: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= at_least


def _validate_drawn(shapes, bad) -> None:
    """Drawn patches: a list of closed outlines, each of 3 or more [x, y] points."""
    if not isinstance(shapes, list) or len(shapes) > MAX_DRAWN_PATCHES:
        bad(f"drawn patches must be a list of at most {MAX_DRAWN_PATCHES} shapes")
    for shape in shapes:
        if not isinstance(shape, list) or not 3 <= len(shape) <= MAX_DRAWN_POINTS:
            bad(f"a drawn patch is an outline of 3 to {MAX_DRAWN_POINTS} points")
        if not all(isinstance(p, list) and len(p) == 2 and _finite(*p) and abs(p[0]) <= 100 and abs(p[1]) <= 100 for p in shape):
            bad("each point of a drawn patch is [x, y], two numbers")
        xs, ys = [p[0] for p in shape], [p[1] for p in shape]
        if max(xs) - min(xs) <= 0 or max(ys) - min(ys) <= 0:
            bad("a drawn patch must cover some of the canvas")


RATE_KEYS = ("column", "neuron", "input", "scale", "frozen")
MAX_RATE = 10.0


def _validate_rates(rates, net: NetworkSpec, fail) -> None:
    """TrainSpec.rates: each entry names a column (1 on), maybe a neuron in it and an input of that
    neuron, all inside the network's chain (net/weights.py), with a scale from 0 to MAX_RATE."""
    from ..net.weights import chain_sizes

    def bad(message: str) -> None:
        fail(f"training: {message}")

    if not isinstance(rates, list):
        bad("rates must be a list")
    sizes = chain_sizes(net)
    seen: set[tuple] = set()
    for r in rates:
        if not isinstance(r, dict) or set(r) != set(RATE_KEYS):
            bad(f"a rate needs exactly {', '.join(RATE_KEYS)}")
        column, neuron, inp = r["column"], r["neuron"], r["input"]
        if not _whole(column, 1) or column >= len(sizes):
            bad(f"a rate's column must be 1 to {len(sizes) - 1}")
        if neuron is not None and (not _whole(neuron, 0) or neuron >= sizes[column]):
            bad(f"column {column} has {sizes[column]} neurons")
        if inp is not None and (neuron is None or not _whole(inp, 0) or inp >= sizes[column - 1]):
            bad(f"a rate's input needs a neuron, and the neurons of column {column} have {sizes[column - 1]} inputs")
        if not _finite(r["scale"]) or isinstance(r["scale"], bool) or not 0 <= r["scale"] <= MAX_RATE:
            bad(f"a rate's scale must be from 0 to {MAX_RATE:g}")
        if not isinstance(r["frozen"], bool):
            bad("a rate's frozen must be true or false")
        key = (column, neuron, inp)
        if key in seen:
            bad("two rates for the same part of the network")
        seen.add(key)


def _validate_train(spec: TrainSpec, fail) -> None:
    def bad(message: str) -> None:
        fail(f"training: {message}")

    if spec.optimizer not in ("adam", "sgd", *NEW_OPTIMISERS):
        bad(f"optimizer must be adam, sgd, {', '.join(NEW_OPTIMISERS)}, got {spec.optimizer!r}")
    if not _finite(spec.adam_momentum, spec.sgd_momentum, spec.muon_momentum) or not all(0 <= m <= 0.999 for m in (spec.adam_momentum, spec.sgd_momentum, spec.muon_momentum)):
        bad("momentum must be between 0 and 0.999")
    if not _finite(spec.temperature) or not 0 <= spec.temperature <= 4:
        bad("the temperature must be between 0 and 4")
    if spec.weight_constraint not in ("none", "singular"):
        bad(f"the weight constraint must be none or singular, got {spec.weight_constraint!r}")
    if not _finite(spec.constraint_strength) or not 0 <= spec.constraint_strength <= 1:
        bad("the constraint strength must be between 0 and 1")
    if not _finite(spec.lr) or spec.lr <= 0:
        bad("the learning rate must be a number greater than 0")
    if not _finite(spec.lr_decay) or not 0 < spec.lr_decay <= 1:
        bad("the learning-rate decay must be greater than 0 and at most 1")
    if not _whole(spec.decay_every, 1) or not _whole(spec.preview_every, 1):
        bad("decay and preview intervals must be whole numbers of at least 1")
    if not _whole(spec.warmup, 0) or spec.warmup > 100000:
        bad("the warmup must be a whole number of steps from 0 to 100000")
    if spec.schedule not in ("step", "cosine"):
        bad(f"the schedule must be step or cosine, got {spec.schedule!r}")
    if not _finite(spec.lr_end) or not 0 <= spec.lr_end <= 1:
        bad("the end rate must be between 0 and 1")
    if not _finite(spec.ema) or not 0 <= spec.ema < 1:
        bad("smoothing (ema) must be at least 0 and below 1")
    if not _finite(spec.clip_norm) or spec.clip_norm < 0:
        bad("gradient clipping must be a number of at least 0, 0 for none")
    if not _finite(spec.first_lr) or not 0 < spec.first_lr <= 10:
        bad("the first layer's rate must be greater than 0 and at most 10")
    if not _whole(spec.fourier_anneal, 0) or spec.fourier_anneal > 100000:
        bad("the Fourier annealing must be a whole number of steps from 0 to 100000")
    if not _whole(spec.max_steps, 0):
        bad("the step limit must be a whole number, 0 for none")
    if not _whole(spec.resolution, TRAIN_RESOLUTION[0]) or spec.resolution > TRAIN_RESOLUTION[1]:
        bad(f"the resolution must be between {TRAIN_RESOLUTION[0]} and {TRAIN_RESOLUTION[1]} pixels")
    if not _finite(spec.z_noise, spec.coord_noise) or spec.z_noise < 0 or spec.coord_noise < 0:
        bad("noise amounts must be numbers of at least 0")
    if spec.trainable not in ("all", "freeze_readout"):
        bad(f"unknown trainable setting {spec.trainable!r}")
    if spec.sampling not in TRAIN_SAMPLING:
        bad(f"sampling must be one of {TRAIN_SAMPLING}, got {spec.sampling!r}")
    if not _finite(spec.emphasis) or not 0 <= spec.emphasis <= 1:
        bad("the emphasis must be between 0 and 1")
    if not _whole(spec.points, 0) or spec.points > MAX_TRAIN_POINTS:
        bad(f"points per step must be a whole number from 0 (as many as the grid) to {MAX_TRAIN_POINTS}")
    if not _whole(spec.patches, TRAIN_PATCHES[0]) or spec.patches > TRAIN_PATCHES[1]:
        bad(f"the number of patches must be a whole number from {TRAIN_PATCHES[0]} to {TRAIN_PATCHES[1]}")
    if not _whole(spec.patch_size, TRAIN_PATCH_SIZE[0]) or spec.patch_size > TRAIN_PATCH_SIZE[1]:
        bad(f"a patch must be {TRAIN_PATCH_SIZE[0]} to {TRAIN_PATCH_SIZE[1]} pixels along a side")
    if not _finite(spec.patch_min, spec.patch_max) or not TRAIN_PATCH_SHARE[0] <= spec.patch_min <= spec.patch_max <= TRAIN_PATCH_SHARE[1]:
        bad(f"patches cover between {TRAIN_PATCH_SHARE[0]:.0%} and {TRAIN_PATCH_SHARE[1]:.0%} of the canvas's short side, the smallest no larger than the largest")
    _validate_drawn(spec.drawn_patches, bad)
    if not isinstance(spec.whole_canvas, bool):
        bad("whole_canvas must be true or false")
    if len(spec.objectives) > MAX_OBJECTIVES:
        bad(f"at most {MAX_OBJECTIVES} objectives")
    seen: set[str] = set()
    for o in spec.objectives:
        if not isinstance(o.id, str) or not o.id or o.id in seen:
            bad("every objective needs its own id")
        seen.add(o.id)
        if o.kind not in OBJECTIVE_KINDS:
            bad(f"unknown objective kind {o.kind!r}")
        if not _finite(o.weight) or o.weight < 0:
            bad("objective weights must be numbers of at least 0")
        if o.kind in OBJECTIVE_SOURCES and o.source not in OBJECTIVE_SOURCES[o.kind]:
            bad(f"the {o.kind} objective cannot compare against {o.source!r}")
        if not _finite(o.detail) or not 0.01 <= o.detail <= 1:
            bad("detail must be between 0.01 and 1")
        needs_image = o.source == "image" and (o.kind in ("image", "style", "map") or (o.kind == "spectral" and o.spectrum == "image"))
        if needs_image and not o.asset:
            bad(f"the {o.kind} objective needs an image")
        if not isinstance(o.channels, str) or set(o.channels) - set("rgba") or len(set(o.channels)) != len(o.channels):
            bad(f"channels must be letters of 'rgba', each once, got {o.channels!r}")
        if o.outside not in ("free", "clear", "fade"):
            bad(f"outside must be free, clear or fade, got {o.outside!r}")
        if not _finite(o.feather, o.edge) or not 0 <= o.feather <= 1 or not -1 <= o.edge <= 1:
            bad("feather must be from 0 to 1 and the edge shift from -1 to 1 (fractions of the canvas height)")
        if o.source == "layer" and not o.layer:
            bad(f"the {o.kind} objective needs a layer to aim at")
        if not _finite(o.size, o.softness) or not 0 < o.size <= 2 or not 0 <= o.softness <= 1:
            bad("a vignette needs a size above 0 (up to 2) and a softness from 0 to 1")
        if o.fit not in FITS:
            bad(f"fit must be one of {FITS}, got {o.fit!r}")
        if o.kind == "image" and o.metric not in IMAGE_METRICS:
            bad(f"image metric must be one of {IMAGE_METRICS}, got {o.metric!r}")
        if not _finite(o.mix_pixels, o.mix_gradient, o.mix_laplacian) or not all(0 <= m <= 2 for m in (o.mix_pixels, o.mix_gradient, o.mix_laplacian)):
            bad("a goal's loss terms (mix_pixels, mix_gradient, mix_laplacian) must each be from 0 to 2")
        if not _finite(o.mix_size) or not 0.002 <= o.mix_size <= 0.05:
            bad("a goal's edge size must be from 0.002 to 0.05 of the canvas's short side")
        if o.error not in ("squared", "absolute"):
            bad(f"errors must be squared or absolute, got {o.error!r}")
        if not isinstance(o.scales, int) or isinstance(o.scales, bool) or not 1 <= o.scales <= 4:
            bad("scales must be a whole number from 1 to 4")
        if o.kind == "style" and (len(o.style_weights) != 5 or not _finite(*o.style_weights) or min(o.style_weights) < 0):
            bad("style needs five layer weights of at least 0")
        if o.kind == "spectral" and (o.spectrum not in ("image", "slope") or not _finite(o.beta)):
            bad("spectral needs a reference image or a finite slope")
        if o.kind == "map":
            for f in (o.map_from, o.map_to):
                if f not in MAP_FEATURES:
                    bad(f"a map's target and layer must each be one of {MAP_FEATURES}, got {f!r}")
            if not isinstance(o.map_invert, bool) or not isinstance(o.map_local, bool):
                bad("a map's invert and local must be true or false")
            if not _finite(o.map_size) or not 0.02 <= o.map_size <= 0.5:
                bad("a map's size must be from 0.02 to 0.5 of the canvas's short side")
        if not _finite(o.style_scale, o.style_colour) or not 0.1 <= o.style_scale <= 4 or not 0 <= o.style_colour <= 1:
            bad("style scale must be from 0.1 to 4 and its colour from 0 to 1")
        if not _finite(o.band_low, o.band_high) or not 0 <= o.band_low < o.band_high <= 1 or not isinstance(o.spectrum_colour, bool):
            bad("the range of detail must run from 0 to 1, its start below its end")


def _validate_effects(layer, fail) -> None:
    from ..effects.base import check_params
    from ..effects.registry import effects

    if not isinstance(layer.effects_on, bool):
        fail("effects_on must be true or false")
    if not isinstance(layer.effects, list):
        fail("effects must be a list")
    seen: set[str] = set()
    for e in layer.effects:
        if not isinstance(e.id, str) or not e.id or e.id in seen:
            fail("every effect needs its own id")
        seen.add(e.id)
        if not isinstance(e.kind, str) or not e.kind:
            fail("every effect needs a kind")
        if not isinstance(e.enabled, bool):
            fail(f"effect {e.id!r}: enabled must be true or false")
        if not isinstance(e.params, dict):
            fail(f"effect {e.id!r}: params must be an object")
        mod = effects().get(e.kind)
        if mod is not None:
            try:
                check_params(mod.SPEC, e.params)
            except ValueError as err:
                fail(f"effect {e.id!r} ({e.kind}): {err}")


def validate_net(spec: NetworkSpec, z: list[float]) -> None:
    """Raise DocumentError when a network recipe cannot be built (thumbnails of recipes outside a document)."""

    def fail(message: str) -> None:
        raise DocumentError(message)

    _validate_net(spec, z, fail)


def _validate_sources(doc: Document) -> None:
    """A mask may read another layer, or its own layer, and a network's image inputs may read other
    layers, but no layer may read back round to itself through others. A group reads all it holds."""
    reads: dict[str, set[str]] = {}
    for l in doc.layers:
        if isinstance(l, CPPNLayer) and any(i.layer == l.id for i in l.net.image_inputs):
            raise DocumentError(f"layer {l.name!r}: an image input cannot read its own layer")
        reads[l.id] = layer_groups.reads(l)
    for l in doc.layers:
        if l.group:
            reads[l.group].add(l.id)

    clear: set[str] = set()  # layers that no loop is reached from

    def loops(at: str, path: set[str]) -> bool:
        for nxt in reads.get(at, ()):
            if nxt in path or (nxt not in clear and loops(nxt, path | {nxt})):
                return True
        clear.add(at)
        return False

    for l in doc.layers:
        if l.id not in clear and loops(l.id, {l.id}):
            raise DocumentError(f"layer {l.name!r}: layers would read each other in a loop")


def validate(doc: Document) -> None:
    """Raise DocumentError naming the layer and field of the first problem found."""
    for name, count in (("origin", 2), ("reach", 4)):
        value = getattr(doc.canvas, name)
        if value is not None and (not isinstance(value, (list, tuple)) or len(value) != count or not _finite(*value)):
            raise DocumentError(f"the canvas's {name} must be {count} finite numbers")
    if doc.canvas.width_px < 1 or doc.canvas.height_px < 1:
        raise DocumentError("canvas width and height must be at least 1 pixel")
    if not _finite(doc.canvas.dpi) or doc.canvas.dpi <= 0:
        raise DocumentError("canvas dpi must be a number greater than 0")
    if doc.canvas.background is not None:
        try:
            parse_hex(doc.canvas.background)
        except ValueError as e:
            raise DocumentError(f"canvas background {e}") from e
    problem = layer_groups.check(doc.layers)
    if problem:
        raise DocumentError(problem)
    _validate_sources(doc)

    seen: set[str] = set()
    for layer in doc.layers:

        def fail(message: str, layer=layer) -> None:
            raise DocumentError(f"layer {layer.name!r}: {message}")

        if layer.id in seen:
            fail(f"duplicate layer id {layer.id!r}")
        seen.add(layer.id)
        if not _finite(layer.opacity) or not 0.0 <= layer.opacity <= 1.0:
            fail("opacity must be between 0 and 1")
        if layer.blend not in BLEND_MODE_NAMES and not (layer.blend == PASS_THROUGH and isinstance(layer, GroupLayer)):
            fail(f"unknown blend mode {layer.blend!r}")
        _validate_transform(layer.transform, "transform", fail)
        _validate_effects(layer, fail)
        if layer.mask is not None:
            _validate_transform(layer.mask.transform, "mask transform", fail)
            if not _finite(layer.mask.fill) or not 0.0 <= layer.mask.fill <= 1.0:
                fail("mask fill must be between 0 and 1")
            if layer.mask.channel not in MASK_CHANNELS:
                fail(f"mask channel must be one of {MASK_CHANNELS}, got {layer.mask.channel!r}")
            if not layer.mask.layer and not layer.mask.asset:
                fail("a mask needs an image or a layer to be made from")
        if isinstance(layer, GroupLayer) and not isinstance(layer.folded, bool):
            fail("folded must be true or false")
        if isinstance(layer, ImageLayer) and layer.kind not in IMAGE_KINDS:
            fail(f"an image layer's kind must be one of {IMAGE_KINDS}, got {layer.kind!r}")
        if isinstance(layer, ImageLayer) and layer.frame is not None:
            f = layer.frame
            if not isinstance(f, (list, tuple)) or len(f) != 4 or not _finite(*f) or not (f[2] > f[0] and f[3] > f[1]):
                fail("frame must be [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
        if isinstance(layer, FillLayer):
            _validate_fill(layer, fail)
        if isinstance(layer, TextLayer):
            _validate_text(layer, fail)
        if isinstance(layer, CPPNLayer):
            _validate_net(layer.net, layer.z, fail)
            if layer.train is not None:
                _validate_train(layer.train, fail)
                _validate_rates(layer.train.rates, layer.net, fail)
                if not isinstance(layer.train.through_effects, bool):
                    fail("training: through_effects must be true or false")
            if not _whole(layer.trained_steps, 0):
                fail("trained_steps must be a whole number of at least 0")
