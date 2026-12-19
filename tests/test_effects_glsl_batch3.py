"""GLSL parity for Painterly, Outline, Drop shadow, Glow, Ripple, Polar and Repeat past their defaults."""

from cppn_studio.document.model import Transform
from cppn_studio.effects.base import Space

from test_effects import space_for
from test_effects_glsl import _check, ctx  # noqa: F401  (the fixture)

PLACED = Transform(tx=0.2, ty=-0.1, rotation=0.5, scale=1.5)


def test_parity_warps_off_centre(ctx):
    space = Space(space_for().region, PLACED)
    _check(ctx, "ripple", space, {"centre": [0.3, -0.2], "amount": 0.04, "wavelength": 0.2, "angle": 1.1})
    _check(ctx, "ripple", space, {"centre": [0.3, -0.2], "amount": 0.04, "wavelength": 0.2, "shape": "Rings"})
    _check(ctx, "polar", space, {"centre": [0.3, -0.2], "radius": 0.4, "angle": 0.9})
    _check(ctx, "repeat", space, {"centre": [0.3, -0.2], "size": 0.3, "angle": 0.4})
    _check(ctx, "repeat", space, {"centre": [0.3, -0.2], "size": 0.3, "angle": 0.4, "mirror": True})


def test_parity_painterly_wide(ctx):
    """Painterly far past six taps a side: the spread-out taps agree too; and at a few pixels."""
    base = space_for()
    _check(ctx, "painterly", Space(base.region, Transform(scale=4.0)), {"radius": 0.05})
    _check(ctx, "painterly", base, {"radius": 0.08})


def test_parity_shadow_outline_glow_wide(ctx):
    space = Space(space_for().region, Transform(rotation=0.7, scale=3.0))
    _check(ctx, "drop_shadow", space, {"distance": 0.1, "angle": 2.0, "blur": 0.05, "colour": "#3366cc"})
    _check(ctx, "outline", space, {"width": 0.04, "smooth": 0.01, "colour": "#ffbf40"})
    _check(ctx, "glow", space, {"radius": 0.08, "threshold": 0.3, "strength": 2.5, "colour": "#ff8040"})


def test_parity_threshold_channels(ctx):
    for channel in ("rgb", "rgba"):
        _check(ctx, "threshold", space_for(), {"level": 0.4, "softness": 0.1, "channel": channel})
