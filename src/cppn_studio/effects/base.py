"""The effect module contract: parameter specs, the pixel space, and resolving settings to pixels.

Each effect folder holds effect.py (SPEC, REACH, apply), effect.glsl and icon.svg. Tensors are
(H, W, 4) float32 premultiplied RGBA. apply() gets *resolved* params: see resolve().

An effect that only moves the picture (each output pixel is the input read somewhere else) also
gives warp(xs, ys, p) -> (xs', ys'): where output positions (col, row, any shape) read from, in
apply's pixels, with apply = sample_at(rgba, *warp(*pixel_centres(rgba), p)). Training then asks
the network at the moved places instead of moving its pixels (registry.warp_points). Mirror,
Twirl, Ripple, Polar and Repeat have one; any new warp should too.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F

from ..document.model import Canvas, Transform
from ..net.coords import Region, pixel_size

GROUPS = ("Colour", "Blur", "Edges", "Tone", "Alpha", "Shape", "Distort", "Stylise")

GLSL_PRELUDE = """#version 300 es
precision highp float;
uniform sampler2D uIn;
uniform sampler2D uOrig;
uniform vec2 uSize;
in vec2 vPx;
out vec4 outColor;
vec4 at(vec2 px) { return texture(uIn, clamp(px, vec2(0.5), uSize - 0.5) / uSize); }
vec4 effect();
void main() { outColor = effect(); }
"""


@dataclass(frozen=True)
class Param:
    name: str
    kind: Literal["amount", "choice", "flag", "colour", "point", "curves"]
    label: str
    help: str
    default: Any
    min: float | None = None
    max: float | None = None
    choices: tuple[str, ...] = ()
    # size: a share of the canvas's short side; angle: a direction (turns with the layer); turn: an
    # amount of turning (radians, not a direction); point: a layer-space point. Angles and turns show in degrees.
    unit: Literal["size", "angle", "turn", "point", None] = None
    step: float | None = None  # amounts snap to multiples of this from min (1 for a whole number)
    icon: str | None = None  # the UI icon on the setting's row, when its kind and name do not pick a fitting one
    like: str | None = None  # until it is set it has this other param's value, not `default` (Repeat's height: its width)
    when: tuple[str, tuple[str, ...]] | None = None  # (a choice param, the choices it counts for): the UI hides it for the others


@dataclass(frozen=True)
class EffectSpec:
    kind: str
    label: str
    group: Literal["Colour", "Blur", "Edges", "Tone", "Alpha", "Shape", "Distort", "Stylise"]
    help: str
    params: tuple[Param, ...]
    training: Literal["exact", "soft", "skip"]
    local: bool
    picture: Literal["split", "curve", "handle"]
    training_note: str = ""  # required for "soft" (the surrogate) and "skip" (why left out)
    # settings for the picker's picture of the effect, strong enough to show what it does at a
    # thumbnail's size (the effect is still added at its defaults)
    preview: dict = field(default_factory=dict, hash=False)


def short_side(canvas: Canvas) -> float:
    """The canvas's short side in canvas units: 2 (the height) unless the canvas is portrait."""
    return 2.0 * min(canvas.width_px / canvas.height_px, 1.0)


@dataclass(frozen=True)
class Space:
    """Where a layer's pixels sit: the render region, the layer's placement and the canvas's short
    side (canvas units, see short_side; 2 on a square or landscape canvas)."""

    region: Region
    transform: Transform
    short: float = 2.0
    origin: tuple[float, float] = (0.0, 0.0)  # where patterns laid on the document start (Canvas.origin)

    def px(self, size: float) -> float:
        """A size (a share of the canvas's short side) to pixels."""
        return size * self.short * self.transform.scale / pixel_size(self.region)

    def point(self, xy: tuple[float, float]) -> tuple[float, float]:
        """A layer-space point to (col, row) of the region's pixels."""
        t, r = self.transform, self.region
        c, s = math.cos(t.rotation), math.sin(t.rotation)
        x = t.tx + c * t.scale_x * xy[0] - s * t.scale_y * xy[1]
        y = t.ty + s * t.scale_x * xy[0] + c * t.scale_y * xy[1]
        dx = (r.x1 - r.x0) / r.width
        dy = (r.y1 - r.y0) / r.height
        return ((x - r.x0) / dx, (y - r.y0) / dy)

    def angle(self, a: float) -> float:
        """A layer-space orientation to the pixel grid's (rows increase with y, so no flip)."""
        return a + self.transform.rotation


def space_on(region: Region, layer, canvas: Canvas) -> Space:
    """The space of a layer's effects, drawn over `region` of `canvas`."""
    return Space(region, layer.transform, short_side(canvas) * layer.effect_scale, tuple(canvas.origin or (0.0, 0.0)))


def reach_of(reach, params: dict) -> float:
    """How far (a share of the canvas's short side, like sizes) an effect reads from. 0 = local, "inf" = anywhere."""
    if reach == 0:
        return 0.0
    if reach == "inf":
        return math.inf
    value = reach["factor"] * float(params[reach["param"]])
    if "plus" in reach:
        value += abs(float(params[reach["plus"]]))
    return value


def _hex_to_rgb(value: str) -> tuple[float, float, float]:
    v = value.lstrip("#")
    return tuple(int(v[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def sample_at(rgba: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """(H, W, 4) read bilinearly at continuous pixel coordinates (H, W each; pixel centres at +0.5), edges clamped."""
    h, w = rgba.shape[:2]
    grid = torch.stack([2 * px / w - 1, 2 * py / h - 1], dim=-1).unsqueeze(0)
    x = rgba.permute(2, 0, 1).unsqueeze(0)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.squeeze(0).permute(1, 2, 0)


def pixel_centres(rgba: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The (col, row) coordinates of every pixel's centre, as two (H, W) tensors."""
    h, w = rgba.shape[:2]
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=rgba.dtype, device=rgba.device), torch.arange(w, dtype=rgba.dtype, device=rgba.device), indexing="ij"
    )
    return xs + 0.5, ys + 0.5


def clamp_amount(p: Param, v: float) -> float:
    """An amount held to its parameter's range, and to its step if it has one."""
    v = float(v)
    if p.step and p.min is not None:
        v = p.min + round((v - p.min) / p.step) * p.step
    if p.min is not None:
        v = max(p.min, v)
    if p.max is not None:
        v = min(p.max, v)
    return v


_HEX = re.compile(r"#[0-9a-fA-F]{6}")


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_param(p: Param, v):
    """A param's value as it is stored, or ValueError naming what is wrong with it.

    Amounts must be finite numbers and come back held to their range and step (a value already
    in range keeps its exact form), choices one of the choices, flags true or false, colours
    "#rrggbb", points two finite numbers (returned as a list), curves an object by channel (see
    composite/adjust.check_curves).
    """
    if p.kind == "amount":
        if not _number(v):
            raise ValueError(f"{p.name} must be a finite number, got {v!r}")
        held = clamp_amount(p, v)
        return v if abs(held - v) <= 1e-9 * max(1.0, abs(v)) else held
    if p.kind == "choice":
        if not isinstance(v, str) or v not in p.choices:
            raise ValueError(f"{p.name} must be one of {list(p.choices)}, got {v!r}")
        return v
    if p.kind == "flag":
        if not isinstance(v, bool):
            raise ValueError(f"{p.name} must be true or false, got {v!r}")
        return v
    if p.kind == "colour":
        if not isinstance(v, str) or not _HEX.fullmatch(v):
            raise ValueError(f"{p.name} must be a colour like #rrggbb, got {v!r}")
        return v
    if p.kind == "point":
        if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(_number(c) for c in v):
            raise ValueError(f"{p.name} must be a point of two finite numbers, got {v!r}")
        return [v[0], v[1]]
    if p.kind == "curves":
        from ..composite.adjust import check_curves

        return check_curves(v)
    raise ValueError(f"{p.name} has an unknown kind {p.kind!r}")


def value_of(spec: EffectSpec, params: dict, p: Param):
    """A param's value as stored, or what it has while it is not set."""
    if p.name in params:
        return params[p.name]
    if p.like:
        return value_of(spec, params, next(q for q in spec.params if q.name == p.like))
    return p.default


def check_params(spec: EffectSpec, params: dict) -> dict:
    """The params with every known one checked by check_param; names the spec lacks are kept as they are."""
    by_name = {p.name: p for p in spec.params}
    return {k: check_param(by_name[k], v) if k in by_name else v for k, v in params.items()}


def resolve(spec: EffectSpec, params: dict, space: Space) -> dict:
    """Fill defaults, clamp to ranges and convert by unit, for apply().

    Sizes become pixels, angles pixel-grid orientations, points (col, row); a choice becomes its
    index, a colour "#rrggbb" a float triple, a flag a bool; curves are passed on (a copy). `doc_origin`
    is always added: where the document's patterns start, its (0, 0) unless the canvas was reframed, as (col, row) of the region's pixels.
    """
    out: dict = {}
    for p in spec.params:
        v = value_of(spec, params, p)
        if p.kind == "amount":
            v = clamp_amount(p, v)
            if p.unit == "size":
                v = space.px(v)
            elif p.unit == "angle":
                v = space.angle(v)
        elif p.kind == "choice":
            v = p.choices.index(v) if v in p.choices else p.choices.index(p.default)
        elif p.kind == "flag":
            v = bool(v)
        elif p.kind == "colour":
            v = _hex_to_rgb(v)
        elif p.kind == "point":
            v = space.point((float(v[0]), float(v[1])))
        elif p.kind == "curves":
            v = copy.deepcopy(v) if isinstance(v, dict) else {}
        out[p.name] = v
    # Where the document's origin falls in the region's pixels, for effects whose pattern sits on the
    # document (Grain, Pixelate, Halftone, Dither): panning or zooming then moves the pattern with the picture.
    r = space.region
    (ox, oy) = space.origin
    out["doc_origin"] = ((ox - r.x0) * r.width / (r.x1 - r.x0), (oy - r.y0) * r.height / (r.y1 - r.y0))
    return out
