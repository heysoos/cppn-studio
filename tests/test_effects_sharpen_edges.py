import torch

from cppn_studio.effects import registry
from cppn_studio.effects.base import resolve

from test_effects import space_for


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


def test_sharpen_constant_unchanged():
    x = grey(0.4)
    assert (run("sharpen", {}, x) - x).abs().max() < 1e-5


def test_sharpen_overshoots_bright_side_of_step():
    x = step(0.5, 0.8)
    out = run("sharpen", {"amount": 1.0, "radius": 0.02}, x)
    assert out[12, 16, 0] > 0.8 + 0.01
    assert out[12, 15, 0] < 0.5 - 0.01
    assert (out[..., :3] <= out[..., 3:] + 1e-6).all()


def test_sharpen_amount_zero_is_identity():
    x = step(0.5, 0.8)
    assert (run("sharpen", {"amount": 0.0}, x) - x).abs().max() < 1e-5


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
