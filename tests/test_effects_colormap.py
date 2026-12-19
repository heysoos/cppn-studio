"""Colormap: a tone picks a colour from a named map (viridis, magma, ...)."""

import torch

from cppn_studio.effects import registry
from cppn_studio.effects.base import resolve

from test_effects import space_for
from test_effects_glsl import _check, ctx  # noqa: F401  (the fixture)


def run(params, x):
    mod = registry.effects()["colormap"]
    return mod.apply(x, resolve(mod.SPEC, params, space_for(x.shape[1], x.shape[0])))


def flat(rgb, a=1.0):
    x = torch.zeros(4, 4, 4)
    x[..., :3] = torch.tensor(rgb) * a
    x[..., 3] = a
    return x


def hexrgb(h):
    return torch.tensor([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def test_ends_of_the_map():
    assert torch.allclose(run({"map": "viridis"}, flat((0.0, 0.0, 0.0)))[0, 0, :3], hexrgb("#440154"), atol=1e-3)
    assert torch.allclose(run({"map": "viridis"}, flat((1.0, 1.0, 1.0)))[0, 0, :3], hexrgb("#fde725"), atol=1e-3)
    assert torch.allclose(run({"map": "viridis", "reverse": True}, flat((1.0, 1.0, 1.0)))[0, 0, :3], hexrgb("#440154"), atol=1e-3)


def test_reads_the_chosen_channel_and_keeps_opacity():
    out = run({"map": "magma", "of": "red"}, flat((1.0, 0.0, 0.0), a=0.5))
    assert torch.allclose(out[0, 0], torch.cat([hexrgb("#fcfdbf") * 0.5, torch.tensor([0.5])]), atol=1e-3)


def test_amount_zero_is_identity():
    x = flat((0.2, 0.5, 0.7), a=0.8)
    assert (run({"amount": 0.0}, x) - x).abs().max() < 1e-5


def test_every_map_and_channel_matches_glsl(ctx):
    mod = registry.effects()["colormap"]
    choices = {p.name: p.choices for p in mod.SPEC.params}
    for m in choices["map"]:
        _check(ctx, "colormap", space_for(), {"map": m, "reverse": m == "turbo"})
    for of in choices["of"]:
        _check(ctx, "colormap", space_for(), {"of": of, "amount": 0.7})
