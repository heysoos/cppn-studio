import torch

from cppn_studio.effects import registry
from cppn_studio.effects.base import resolve

from test_effects import space_for


def run(kind, params, x, soft=False):
    mod = registry.effects()[kind]
    return mod.apply(x, resolve(mod.SPEC, params, space_for(x.shape[1], x.shape[0])), soft=soft)


def grey(v, a=1.0, h=4, w=4):
    x = torch.zeros(h, w, 4)
    x[...] = torch.tensor([v * a, v * a, v * a, a])
    return x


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
