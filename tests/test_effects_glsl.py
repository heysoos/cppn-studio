"""Each effect's GLSL (the live canvas) must agree with its torch apply() (render, export, training)."""

import math

import numpy as np
import pytest
import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, resolve
from cppn_studio.net.coords import Region

from effect_helpers import KINDS, ref_image, space_for

moderngl = pytest.importorskip("moderngl")

TOL = 2 / 255
VERTEX = """#version 330
in vec2 pos;
uniform vec2 uSize;
out vec2 vPx;
void main() { gl_Position = vec4(pos, 0.0, 1.0); vPx = (pos * 0.5 + 0.5) * uSize; }
"""


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context()
    except Exception as e:  # no GL driver, headless CI
        pytest.skip(f"no standalone OpenGL context: {e}")
    yield c
    c.release()


def _fragment(src: str) -> str:
    return src.replace("#version 300 es", "#version 330", 1)


def _set(prog, name: str, value) -> None:
    if name not in prog:  # the compiler dropped an unused uniform
        return
    u = prog[name]
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, (list, tuple)):
        value = tuple(float(v) for v in value)
    elif u.fmt.endswith("i") or u.fmt.endswith("I"):
        value = int(value)
    else:
        value = float(value)
    u.value = value


def run_glsl(ctx, passes: list[str], rgba: np.ndarray, uniforms: dict) -> np.ndarray:
    """Run an effect's passes over (H, W, 4) float32 RGBA; row 0 of the array is row 0 of the output.

    Textures are RGBA32F, LINEAR, CLAMP_TO_EDGE. Each pass reads the previous pass as uIn;
    uOrig stays the effect's input.
    """
    h, w = rgba.shape[:2]
    quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())

    def texture(data: bytes | None) -> "moderngl.Texture":
        t = ctx.texture((w, h), 4, data, dtype="f4")
        t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        t.repeat_x = t.repeat_y = False
        return t

    orig = texture(np.ascontiguousarray(rgba, dtype="f4").tobytes())
    current = orig
    for src in passes:
        prog = ctx.program(vertex_shader=VERTEX, fragment_shader=_fragment(src))
        vao = ctx.simple_vertex_array(prog, quad, "pos")
        out = texture(None)
        fbo = ctx.framebuffer(color_attachments=[out])
        fbo.use()
        ctx.viewport = (0, 0, w, h)
        current.use(0)
        orig.use(1)
        _set(prog, "uIn", 0)
        _set(prog, "uOrig", 1)
        _set(prog, "uSize", (w, h))
        luts = []
        for name, value in uniforms.items():
            if isinstance(value, np.ndarray):  # a lookup table, on its own texture unit
                unit = 2 + len(luts)
                t = ctx.texture((value.shape[1], value.shape[0]), 4, np.ascontiguousarray(value, dtype="f4").tobytes(), dtype="f4")
                t.filter = (moderngl.LINEAR, moderngl.LINEAR)
                t.repeat_x = t.repeat_y = False
                t.use(unit)
                luts.append(t)
                _set(prog, name, unit)
            else:
                _set(prog, name, value)
        vao.render(moderngl.TRIANGLE_STRIP)
        current = out
    return np.frombuffer(current.read(), dtype="f4").reshape(h, w, 4).copy()


def curves_uniforms(name: str, curves: dict) -> dict:
    """A curves param as the UI sends it: a 257 x 2 lookup table (row 0 the r, g, b, a curves,
    row 1 the All curve in red) and the exposure, contrast and on/off of each channel."""
    from cppn_studio.composite.adjust import LUT_SIZE, curve_lut

    lut = np.zeros((2, LUT_SIZE, 4), dtype="f4")
    lut[1, :, 0] = np.linspace(0, 1, LUT_SIZE)
    on = [0.0] * 4
    for i, ch in enumerate("rgba"):
        c = curves.get(ch) or {}
        lut[0, :, i] = curve_lut(c.get("points"), levels=c.get("levels"))
        on[i] = 1.0 if (c.get("points") or c.get("levels")) else 0.0
    every = curves.get("all") or {}
    lut[1, :, 0] = curve_lut(every.get("points"), levels=every.get("levels"))
    return {
        f"p_{name}": lut,
        f"p_{name}_all": (2.0 ** every.get("exposure", 0.0), every.get("contrast", 0.0)),
        f"p_{name}_all_on": 1.0 if (every.get("points") or every.get("levels")) else 0.0,
        f"p_{name}_exposure": tuple(2.0 ** (curves.get(ch) or {}).get("exposure", 0.0) for ch in "rgba"),
        f"p_{name}_contrast": tuple(float((curves.get(ch) or {}).get("contrast", 0.0)) for ch in "rgba"),
        f"p_{name}_on": tuple(on),
    }


def _uniforms(mod, params: dict, space: Space) -> dict:
    kinds = {p.name: p.kind for p in mod.SPEC.params}
    out = {}
    for k, v in resolve(mod.SPEC, params, space).items():
        if kinds.get(k) == "curves":
            out.update(curves_uniforms(k, v))
        else:
            out[f"p_{k}"] = v
    return out


def _max_params(mod) -> dict:
    """Every amount at its maximum, choices at their last option, flags flipped; the rest default."""
    out = {}
    for p in mod.SPEC.params:
        if p.kind == "amount" and p.max is not None:
            out[p.name] = p.max
        elif p.kind == "choice":
            out[p.name] = p.choices[-1]
        elif p.kind == "flag":
            out[p.name] = not p.default
    return out


def _check(ctx, kind: str, space: Space, only: dict | None = None) -> None:
    mod = registry.effects()[kind]
    passes = registry.split_passes((registry.folder_of(kind) / "effect.glsl").read_text(encoding="utf-8"))
    x = ref_image()
    for params in ((only,) if only is not None else ({}, _max_params(mod))):
        want = mod.apply(x, resolve(mod.SPEC, params, space)).numpy()
        got = run_glsl(ctx, passes, x.numpy(), _uniforms(mod, params, space))
        err = float(np.abs(got - want).max())
        assert err <= TOL, f"{kind} {params}: GLSL differs from torch by {err:.4f} (limit {TOL:.4f})"


@pytest.mark.parametrize("kind", KINDS)
def test_glsl_compiles(ctx, kind):
    src = (registry.folder_of(kind) / "effect.glsl").read_text(encoding="utf-8")
    passes = registry.split_passes(src)
    assert passes
    for p in passes:
        ctx.program(vertex_shader=VERTEX, fragment_shader=_fragment(p))


@pytest.mark.parametrize("kind", KINDS)
def test_parity(ctx, kind):
    _check(ctx, kind, space_for())


@pytest.mark.parametrize("kind", KINDS)
def test_parity_transformed(ctx, kind):
    base = space_for()
    _check(ctx, kind, Space(base.region, Transform(tx=0.2, ty=-0.1, rotation=0.5, scale=1.5)))


@pytest.mark.parametrize("kind", KINDS)
def test_parity_flipped_and_stretched(ctx, kind):
    """With what the canvas hands the shaders held to the engine's in test_effect_placements.py and
    effectPlacement.test.ts, this makes the canvas and the engine agree on flipped layers."""
    _check(ctx, kind, Space(space_for().region, Transform(tx=0.2, ty=0.1, rotation=0.6, scale_x=-1.3, scale_y=0.8)))


def test_parity_large_radius(ctx):
    """Blur far past 16 taps a side (n around 60): its bounded, interpolated taps agree too."""
    base = space_for()
    space = Space(base.region, Transform(scale=4.2))
    mod = registry.effects()["blur"]
    sigma = resolve(mod.SPEC, {"radius": 0.1}, space)["radius"]
    assert math.ceil(3 * sigma) > 50
    _check(ctx, "blur", space)


def test_parity_large_radius_sharpen(ctx):
    """Sharpen's inner blur uses the same bounded taps, so it agrees far past 16 taps a side too."""
    base = space_for()
    space = Space(base.region, Transform(scale=4.2))
    mod = registry.effects()["sharpen"]
    sigma = resolve(mod.SPEC, {"radius": 0.05}, space)["radius"]
    assert math.ceil(3 * sigma) > 16
    _check(ctx, "sharpen", space)


def test_parity_wide_edges(ctx):
    """Edges at a width of about 0.05 on a scaled layer: the wide Sobel taps agree too."""
    base = space_for()
    _check(ctx, "edges", Space(base.region, Transform(scale=4.2)), {"width": 0.05})


def test_parity_choke_spread_and_choke(ctx):
    """Choke at a move many times its smoothing, both ways: the widened blur and level agree."""
    base = space_for()
    space = Space(base.region, Transform(scale=4.0))
    _check(ctx, "choke", space, {"amount": 0.02})
    _check(ctx, "choke", space, {"amount": -0.02})


def test_parity_distort_off_centre(ctx):
    """Twirl and mirror with a centre off the middle and an angle, on a placed layer."""
    base = space_for()
    space = Space(base.region, Transform(tx=0.2, ty=-0.1, rotation=0.5, scale=1.5))
    _check(ctx, "twirl", space, {"centre": [0.3, -0.2], "angle": -5.0, "radius": 0.4})
    for segments in (1, 3, 7):
        _check(ctx, "mirror", space, {"centre": [0.3, -0.2], "angle": 0.7, "segments": segments})


def test_parity_tone_curve_every_channel(ctx):
    lift = [[0, 0, 0.3, 0.3, 1, 1], [0.5, 0.7, 0.3, 0.3, 1, 1], [1, 1, 0.3, 0.3, 1, 1]]
    curves = {
        "all": {"exposure": 0.3, "contrast": -0.2, "levels": [0.1, 1.3, 0.9, 0.05, 0.95], "points": lift},
        "r": {"exposure": -0.4, "contrast": 0.3, "points": lift},
        "g": {"levels": [0.0, 0.7, 1.0, 0.0, 1.0]},
        "b": {"contrast": 0.5},
        "a": {"exposure": 0.2, "levels": [0.0, 1.0, 1.0, 0.1, 0.8]},
    }
    _check(ctx, "tone_curve", space_for(), {"curves": curves})


PLACED = Transform(tx=0.2, ty=-0.1, rotation=0.5, scale=1.5)


def test_parity_warps_off_centre(ctx):
    space = Space(space_for().region, PLACED)
    _check(ctx, "ripple", space, {"centre": [0.3, -0.2], "amount": 0.04, "wavelength": 0.2, "angle": 1.1})
    _check(ctx, "ripple", space, {"centre": [0.3, -0.2], "amount": 0.04, "wavelength": 0.2, "shape": "Rings"})
    _check(ctx, "polar", space, {"centre": [0.3, -0.2], "radius": 0.4, "angle": 0.9})
    _check(ctx, "repeat", space, {"centre": [0.3, -0.2], "size": 0.3, "angle": 0.4})
    _check(ctx, "repeat", space, {"centre": [0.3, -0.2], "size": 0.3, "angle": 0.4, "mirror": True})
    for direction in ("Both", "Horizontal", "Vertical"):
        _check(ctx, "repeat", space, {"centre": [0.3, -0.2], "size": 0.3, "height": 0.15, "angle": 0.4, "direction": direction})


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


def test_parity_every_colormap_map_and_channel(ctx):
    mod = registry.effects()["colormap"]
    choices = {p.name: p.choices for p in mod.SPEC.params}
    for m in choices["map"]:
        _check(ctx, "colormap", space_for(), {"map": m, "reverse": m == "turbo"})
    for of in choices["of"]:
        _check(ctx, "colormap", space_for(), {"of": of, "amount": 0.7})
