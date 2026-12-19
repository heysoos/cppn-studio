"""The Shape group: Stroke (outline), Fill, Drop shadow and Glow."""

import math

import pytest
import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, resolve

from effect_helpers import ref_image, space_for


def run(kind, params, x, space=None, soft=False):
    mod = registry.effects()[kind]
    space = space or space_for(x.shape[1], x.shape[0])
    return mod.apply(x, resolve(mod.SPEC, params, space), soft)


def square(h=48, w=64, colour=(0.2, 0.6, 0.9)):
    """An opaque square (rows 16..32, cols 24..40) on transparency."""
    x = torch.zeros(h, w, 4)
    x[16:32, 24:40] = torch.tensor([*colour, 1.0])
    return x


def noise(h=48, w=64, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x


def straight(x):
    return x[..., :3] / x[..., 3:].clamp_min(1e-6)


def test_outline_rings_the_shape_in_its_colour():
    x = square()
    space = space_for()
    out = run("outline", {"colour": "#ff0000", "width": 0.05, "smooth": 0.005}, x, space)  # width 2.4 px
    assert torch.allclose(out[16:32, 24:40], x[16:32, 24:40], atol=1e-5)  # the shape itself is kept
    near = out[24, 41]  # a pixel and a half right of the square
    assert near[3] > 0.95 and near[0] > 0.95 and near[1] < 0.05
    assert out[24, 50, 3] < 0.01 and out[2, 2, 3] < 1e-6  # past the width: nothing


def test_outline_on_nothing_is_nothing():
    x = torch.zeros(48, 64, 4)
    assert run("outline", {}, x).abs().max() < 1e-6


def test_drop_shadow_falls_at_its_offset():
    x = square()
    space = space_for()
    # distance 0.125 of the short side (48 px) = 6 px; angle 0 points along +cols
    out = run("drop_shadow", {"distance": 0.125, "angle": 0.0, "blur": 0.0, "opacity": 0.5, "colour": "#000000"}, x, space)
    assert torch.allclose(out[16:32, 24:40], x[16:32, 24:40], atol=1e-5)
    shadow = out[24, 43]
    assert shadow[3].item() == pytest.approx(0.5, abs=1e-3) and shadow[:3].abs().max() < 1e-5
    assert out[24, 20, 3] < 1e-6  # nothing on the other side
    # a quarter turn sends it down the rows
    down = run("drop_shadow", {"distance": 0.125, "angle": math.pi / 2, "blur": 0.0, "opacity": 1.0}, x, space)
    assert down[35, 30, 3] > 0.99 and down[24, 43, 3] < 1e-6


def test_drop_shadow_turns_with_the_layer():
    x = square()
    base = space_for()
    turned = Space(base.region, Transform(rotation=math.pi / 2))
    a = run("drop_shadow", {"distance": 0.125, "angle": 0.0, "blur": 0.0, "opacity": 1.0}, x, turned)
    b = run("drop_shadow", {"distance": 0.125, "angle": math.pi / 2, "blur": 0.0, "opacity": 1.0}, x, base)
    assert torch.allclose(a, b, atol=1e-5)


def test_glow_spreads_light_round_bright_parts():
    x = torch.zeros(48, 64, 4)
    x[22:26, 30:34] = 1.0
    out = run("glow", {"radius": 0.1, "threshold": 0.5, "strength": 4.0, "colour": "#ffffff"}, x)
    assert out[24, 38, 3] > 0.05 and out[24, 38, 0] > 0.05  # light past the bright square
    assert out[2, 2, 3] < 1e-3  # but not far off
    assert (out[..., :3] <= out[..., 3:] + 1e-5).all()


def test_fill():
    x = noise(24, 32, 5)
    out = run("fill", {"colour": "#ff0000", "amount": 1.0}, x)
    assert torch.equal(out[..., 3], x[..., 3])
    assert torch.allclose(out[..., 0], x[..., 3]) and torch.allclose(out[..., 1:3], torch.zeros_like(out[..., 1:3]))
    half = run("fill", {"colour": "#ff0000", "amount": 0.5}, x)
    assert torch.allclose(straight(half)[..., 1], straight(x)[..., 1] * 0.5, atol=1e-5)
