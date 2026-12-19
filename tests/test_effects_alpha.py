"""The Alpha group (Choke, Colour to alpha, Opacity) and Threshold."""

import pytest
import torch

from cppn_studio.effects import registry
from cppn_studio.effects.base import resolve

from effect_helpers import space_for


def run_choke(params, x):
    mod = registry.effects()["choke"]
    return mod.apply(x, resolve(mod.SPEC, params, space_for(x.shape[1], x.shape[0])))


def run(kind, params, x, soft=False):
    mod = registry.effects()[kind]
    return mod.apply(x, resolve(mod.SPEC, params, space_for(x.shape[1], x.shape[0])), soft=soft)


def grey(v, a=1.0, h=4, w=4):
    x = torch.zeros(h, w, 4)
    x[...] = torch.tensor([v * a, v * a, v * a, a])
    return x


def noise(h=48, w=64, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x


# ---------------------------------------------------------------- choke


def choke_square(n=200, side=80):
    """An opaque white square (0.4 of the short side) on transparent, premultiplied."""
    x = torch.zeros(n, n, 4)
    a, b = (n - side) // 2, (n + side) // 2
    x[a:b, a:b] = 1.0
    return x


def half(n=200):
    x = torch.zeros(n, n, 4)
    x[:, : n // 2] = 1.0
    return x


def crossing(row: torch.Tensor) -> float:
    """Where (in pixel-edge coordinates) the alpha, falling left to right, crosses 0.5."""
    i = int((row >= 0.5).nonzero().max())
    lo, hi = float(row[i]), float(row[i + 1])
    return i + 0.5 + (lo - 0.5) / (lo - hi)


def test_spread_grows_and_choke_shrinks():
    x = choke_square()
    plain = run_choke({"amount": 0.0}, x)[..., 3].sum()
    spread = run_choke({"amount": 0.02}, x)[..., 3].sum()
    choked = run_choke({"amount": -0.02}, x)[..., 3].sum()
    assert spread > plain + 100 and choked < plain - 100


def test_spread_moves_a_straight_edge_by_the_amount():
    x = choke_square()
    out = run_choke({"amount": 0.02, "smooth": 0.004}, x)  # 4 px
    row = out[100, :, 3]
    left = 60  # first opaque column of the square
    assert row[left - 4 + 1] > 0.5 and row[left - 4 - 2] < 0.5


def test_default_rounds_the_corner():
    x = choke_square()
    out = run_choke({}, x)
    assert out[60, 60, 3] < 0.5  # the square's corner pixel
    assert out[100, 100, 3] > 0.99


def test_colour_stays_unpremultiplied_consistent():
    x = choke_square()
    x[..., :3] *= torch.tensor([1.0, 0.5, 0.25])
    out = run_choke({"amount": 0.01}, x)
    assert (out[..., :3] <= out[..., 3:] + 1e-6).all()
    inside = out[100, 100]
    assert abs(inside[1] / inside[3] - 0.5) < 1e-3


def test_empty_stays_empty():
    assert run_choke({}, torch.zeros(40, 40, 4)).abs().max() == 0


def test_straight_edge_moves_by_amount_at_default_smooth():
    x = half()
    for amount in (0.02, 0.01, -0.01, -0.02):
        out = run_choke({"amount": amount}, x)  # 200 px per unit of size here
        row = out[100, :, 3]
        assert row[150:].abs().max() == 0, amount  # the empty side stays empty
        assert (row[:50] - 1).abs().max() < 1e-6, amount  # the full side stays full
        assert abs(crossing(row) - (100 + amount * 200)) < 1.0, amount


def test_large_spread_does_not_fill_empty_space():
    out = run_choke({"amount": 0.05, "smooth": 0.001}, half())
    assert out[100, 150:, 3].abs().max() == 0


# ---------------------------------------------------------------- colour to alpha, opacity


def test_colour_to_alpha_removes_the_colour():
    x = torch.tensor([1.0, 1.0, 1.0, 1.0]).expand(2, 2, 4).clone()
    assert run("colour_to_alpha", {}, x).abs().max() == 0


def test_colour_to_alpha_far_pixel_unchanged():
    x = torch.tensor([0.1, 0.2, 0.3, 1.0]).expand(2, 2, 4).clone()
    assert (run("colour_to_alpha", {}, x) - x).abs().max() < 1e-5


def test_colour_to_alpha_composites_back():
    """The defining property: the result over the removed colour reproduces the input."""
    p = {"colour": "#000000", "range": 0.0, "falloff": 0.5}
    for px in ([0.25, 0.25, 0.25], [0.3, 0.1, 0.2]):
        x = torch.tensor([*px, 1.0]).expand(2, 2, 4).clone()
        out = run("colour_to_alpha", p, x)[0, 0]
        assert 0 < out[3] < 1
        assert torch.allclose(out[:3], torch.tensor(px), atol=1e-4)  # over black, the colour adds nothing
    p = {"colour": "#ffffff", "range": 0.0, "falloff": 0.5}
    x = torch.tensor([0.75, 0.75, 0.75, 1.0]).expand(2, 2, 4).clone()
    out = run("colour_to_alpha", p, x)[0, 0]
    assert torch.allclose(out[:3] + torch.ones(3) * (1 - out[3]), torch.tensor([0.75] * 3), atol=1e-4)


def test_opacity():
    x = noise(24, 32, 5)
    assert torch.allclose(run("opacity", {"amount": 0.25}, x), x * 0.25)
    assert torch.allclose(run("opacity", {"amount": 1.0}, x), x)


# ---------------------------------------------------------------- threshold


def test_threshold_hard_luma():
    p = {"level": 0.5, "softness": 0.0}
    assert run("threshold", p, grey(0.6))[0, 0, 0] == 1
    assert run("threshold", p, grey(0.4))[0, 0, 0] == 0


def test_threshold_luma_keeps_alpha_and_premultiplies():
    out = run("threshold", {"level": 0.5, "softness": 0.0}, grey(0.8, a=0.5))
    assert torch.allclose(out[0, 0], torch.tensor([0.5, 0.5, 0.5, 0.5]))


def test_threshold_alpha_keeps_colour():
    x = torch.tensor([0.6, 0.3, 0.0, 0.6]).expand(2, 2, 4).clone()
    out = run("threshold", {"level": 0.5, "softness": 0.0, "channel": "alpha"}, x)
    assert torch.allclose(out[0, 0], torch.tensor([1.0, 0.5, 0.0, 1.0]), atol=1e-5)
    x = torch.tensor([0.3, 0.15, 0.0, 0.3]).expand(2, 2, 4).clone()
    assert run("threshold", {"level": 0.5, "softness": 0.0, "channel": "alpha"}, x).abs().max() == 0


def test_threshold_soft_has_gradient_at_zero_softness():
    p = {"level": 0.5, "softness": 0.0}
    x = grey(0.52).requires_grad_(True)
    run("threshold", p, x, soft=True)[..., 0].sum().backward()
    assert x.grad.abs().sum() > 0
    y = grey(0.52).requires_grad_(True)
    run("threshold", p, y, soft=False)[..., 0].sum().backward()
    assert y.grad[..., :3].abs().sum() == 0  # the hard step passes no gradient to the colour


def test_threshold_each_colour_channel():
    """RGB switches red, green and blue on their own: eight colours, the opacity kept."""
    x = torch.tensor([0.6 * 0.5, 0.3 * 0.5, 0.9 * 0.5, 0.5]).expand(2, 2, 4).clone()
    out = run("threshold", {"level": 0.5, "softness": 0.0, "channel": "rgb"}, x)
    assert torch.allclose(out[0, 0], torch.tensor([0.5, 0.0, 0.5, 0.5]), atol=1e-5)


def test_threshold_each_channel_and_opacity():
    x = torch.tensor([0.6 * 0.7, 0.3 * 0.7, 0.9 * 0.7, 0.7]).expand(2, 2, 4).clone()
    out = run("threshold", {"level": 0.5, "softness": 0.0, "channel": "rgba"}, x)
    assert torch.allclose(out[0, 0], torch.tensor([1.0, 0.0, 1.0, 1.0]), atol=1e-5)
    x = torch.tensor([0.6 * 0.3, 0.3 * 0.3, 0.9 * 0.3, 0.3]).expand(2, 2, 4).clone()
    assert run("threshold", {"level": 0.5, "softness": 0.0, "channel": "rgba"}, x).abs().max() == 0
