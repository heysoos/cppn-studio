"""The Shape group (Stroke, Fill, Drop shadow, Glow) and Brightness / contrast, Colour balance, Opacity."""

import pytest
import torch

from cppn_studio.effects import registry
from cppn_studio.effects.base import GROUPS, resolve

from test_effects import space_for

NEW = ("brightness_contrast", "colour_balance", "opacity", "fill")


def run(kind, params, x):
    mod = registry.effects()[kind]
    return mod.apply(x, resolve(mod.SPEC, params, space_for(x.shape[1], x.shape[0])), False)


def noise(h=24, w=32, seed=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x


def straight(x):
    return x[..., :3] / x[..., 3:].clamp_min(1e-6)


def test_shape_group_sits_after_alpha():
    assert GROUPS.index("Shape") == GROUPS.index("Alpha") + 1


def test_groups_and_names():
    fx = registry.effects()
    assert {k: fx[k].SPEC.group for k in ("outline", "fill", "drop_shadow", "glow")} == dict.fromkeys(("outline", "fill", "drop_shadow", "glow"), "Shape")
    assert fx["outline"].SPEC.label == "Stroke"  # the kind stays "outline", so saved projects still open
    assert {k: fx[k].SPEC.group for k in ("brightness_contrast", "colour_balance", "opacity")} == {
        "brightness_contrast": "Colour", "colour_balance": "Colour", "opacity": "Alpha"}
    for k in NEW:
        assert fx[k].SPEC.training == "exact" and fx[k].SPEC.local and fx[k].REACH == 0


def test_colour_group_has_effects_named_before_dither():
    colour = sorted(s.SPEC.label for s in registry.effects().values() if s.SPEC.group == "Colour")
    assert colour.index("Dither") >= 2


@pytest.mark.parametrize("kind", NEW)
def test_transparent_stays_transparent(kind):
    x = noise()
    x[:8] = 0
    out = run(kind, {}, x)
    assert torch.all(out[:8] == 0)
    assert torch.all(out[..., :3] <= out[..., 3:] + 1e-6)  # still premultiplied


def test_brightness_contrast():
    x = noise()
    assert torch.allclose(run("brightness_contrast", {"brightness": 0.0, "contrast": 0.0}, x), x, atol=1e-6)
    up = run("brightness_contrast", {"brightness": 0.5, "contrast": 0.0}, x)
    assert straight(up).mean() > straight(x).mean() and torch.equal(up[..., 3], x[..., 3])
    hi = run("brightness_contrast", {"brightness": 0.0, "contrast": 0.6}, x)
    assert straight(hi).std() > straight(x).std()
    lo = run("brightness_contrast", {"brightness": 0.0, "contrast": -0.6}, x)
    assert straight(lo).std() < straight(x).std()


def test_colour_balance():
    x = noise()
    grey = {"shadows": "#808080", "midtones": "#808080", "highlights": "#808080"}
    assert torch.allclose(run("colour_balance", grey, x), x, atol=1e-6)
    warm = run("colour_balance", {**grey, "highlights": "#ff8000"}, x)
    s0, s1 = straight(x), straight(warm)
    bright = s0.mean(-1) > 0.7
    assert (s1[..., 0] - s0[..., 0])[bright].mean() > 0.05  # highlights pushed to red
    assert (s1[..., 2] - s0[..., 2])[bright].mean() < -0.05
    dark = s0.max(-1).values < 0.2
    assert (s1 - s0)[dark].abs().max() < (s1 - s0)[bright].abs().mean()  # shadows barely move


def test_opacity():
    x = noise()
    assert torch.allclose(run("opacity", {"amount": 0.25}, x), x * 0.25)
    assert torch.allclose(run("opacity", {"amount": 1.0}, x), x)


def test_fill():
    x = noise()
    out = run("fill", {"colour": "#ff0000", "amount": 1.0}, x)
    assert torch.equal(out[..., 3], x[..., 3])
    assert torch.allclose(out[..., 0], x[..., 3]) and torch.allclose(out[..., 1:3], torch.zeros_like(out[..., 1:3]))
    half = run("fill", {"colour": "#ff0000", "amount": 0.5}, x)
    assert torch.allclose(straight(half)[..., 1], straight(x)[..., 1] * 0.5, atol=1e-5)
