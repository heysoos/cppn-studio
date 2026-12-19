"""The Edges group: Edges and Emboss."""

import pytest
import torch

from cppn_studio.effects import registry
from cppn_studio.effects.base import resolve

from effect_helpers import flat, ramp, run as run_wide, space_for


def run(kind, params, x):
    mod = registry.effects()[kind]
    return mod.apply(x, resolve(mod.SPEC, params, space_for(x.shape[1], x.shape[0])))


def grey(v, h=24, w=32):
    x = torch.zeros(h, w, 4)
    x[...] = torch.tensor([v, v, v, 1.0])
    return x


def step(lo, hi, h=24, w=32):
    x = grey(lo, h, w)
    x[:, w // 2 :, :3] = hi
    return x


def test_edges_flat_gives_no_lines():
    out = run("edges", {"keep": "lines"}, grey(0.5))
    assert out[..., 3].abs().max() < 1e-6


def test_edges_step_lines_beside_it():
    x = step(0.0, 1.0, 100, 40)
    out = run("edges", {"width": 0.02, "strength": 1.0, "keep": "lines"}, x)
    assert out[50, 19, 3] > 0.5 and out[50, 20, 3] > 0.5
    assert out[50, 5, 3] < 1e-6
    assert (out[..., :3] <= out[..., 3:] + 1e-6).all()


def test_edges_lines_over_layer_keeps_input():
    x = step(0.2, 0.9, 24, 40)
    out = run("edges", {"keep": "lines over layer", "colour": "#000000"}, x)
    assert out[12, 5, 0] > 0.15 and out[12, 5, 3] == 1.0
    assert out[12, 19, 0] < x[12, 19, 0]


def test_emboss_flat_picture_is_grey():
    out = run_wide("emboss", {}, flat((0.2, 0.9, 0.4), a=0.8))
    assert out[..., :3].std() < 1e-3 and out[0, 0, 0].item() == pytest.approx(0.5 * 0.8, abs=1e-4)


def test_emboss_light_direction_flips_relief():
    x = ramp()
    a = run_wide("emboss", {"angle": 0.0}, x)[32, 48, 0].item()
    b = run_wide("emboss", {"angle": 3.14159265}, x)[32, 48, 0].item()
    assert a > 0.5 > b and a + b == pytest.approx(1.0, abs=1e-3)
