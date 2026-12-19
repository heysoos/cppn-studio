"""Drop shadow: the shape's transparency, blurred and moved, laid under the layer in a colour."""

from __future__ import annotations

import math

from ..base import EffectSpec, Param, pixel_centres, sample_at
from ..blur.effect import gaussian
from ..outline.effect import under

SPEC = EffectSpec(
    kind="drop_shadow",
    label="Drop shadow",
    group="Shape",
    help="Casts a soft shadow of the shape, moved off to one side, under the layer.",
    params=(
        Param("colour", "colour", "Colour", "The colour of the shadow.", "#000000"),
        Param("opacity", "amount", "Opacity", "How dark the shadow is. 0 hides it, 1 is solid under an opaque shape.", 0.6, 0.0, 1.0),
        Param(
            "distance",
            "amount",
            "Distance",
            "How far the shadow is moved from the shape.",
            0.02,
            0.0,
            0.2,
            unit="size",
            icon="shift",
        ),
        Param("angle", "amount", "Angle", "Which way the shadow falls. At 0 it falls to the right.", 0.7854, 0.0, 6.2832, unit="angle"),
        Param(
            "blur",
            "amount",
            "Blur",
            "How soft the shadow is. 0 keeps its edge sharp.",
            0.01,
            0.0,
            0.1,
            unit="size",
        ),
    ),
    training="exact",
    local=False,
    picture="split",
    preview={"opacity": 0.9, "distance": 0.06, "blur": 0.02},
)

REACH = {"param": "blur", "factor": 3, "plus": "distance"}


def apply(rgba, p: dict, soft: bool = False):
    d, a = float(p["distance"]), float(p["angle"])
    xs, ys = pixel_centres(rgba)
    blurred = gaussian(rgba, float(p["blur"]))
    shadow = float(p["opacity"]) * sample_at(blurred, xs - d * math.cos(a), ys - d * math.sin(a))[..., 3:]
    return under(rgba, p["colour"], shadow)
