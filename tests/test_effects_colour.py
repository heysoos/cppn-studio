"""The Colour group: Levels, Posterize, Gradient map, Dither, Vignette, Colormap, Brightness / contrast, Colour balance."""

import pytest
import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import resolve

from effect_helpers import flat, noise_picture, ramp, run, space, space_for


def run_cmap(params, x):
    mod = registry.effects()["colormap"]
    return mod.apply(x, resolve(mod.SPEC, params, space_for(x.shape[1], x.shape[0])))


def straight(x):
    return x[..., :3] / x[..., 3:].clamp_min(1e-6)


def hexrgb(h):
    return torch.tensor([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])


# ---------------------------------------------------------------- levels, posterize


def test_levels_identity_and_clip():
    x = ramp()
    assert (run("levels", {"black": 0.0, "white": 1.0, "midtones": 1.0}, x) - x).abs().max() < 1e-5
    out = run("levels", {"black": 0.25, "white": 0.75, "midtones": 1.0}, x)
    assert out[0, 0, 0] == 0 and out[0, -1, 0] == 1
    assert out[0, 48, 0].item() == pytest.approx((x[0, 48, 0].item() - 0.25) / 0.5, abs=1e-4)


def test_levels_midtones_brighten_and_alpha_kept():
    x = flat((0.4, 0.4, 0.4), a=0.5)
    out = run("levels", {"black": 0.0, "white": 1.0, "midtones": 2.0}, x)
    assert out[0, 0, 0] > x[0, 0, 0] and out[0, 0, 3] == pytest.approx(0.5)
    assert out[0, 0, 0].item() == pytest.approx(0.5 * 0.4 ** 0.5, abs=1e-5)


def test_levels_crossed_points_are_safe():
    out = run("levels", {"black": 0.9, "white": 0.2}, ramp())
    assert torch.isfinite(out).all()


def test_posterize_bands():
    out = run("posterize", {"levels": 4}, ramp())
    vals = {round(v * 3, 4) for v in out[..., 0].unique().tolist()}
    assert vals <= {0.0, 1.0, 2.0, 3.0} and len(vals) == 4
    two = run("posterize", {"levels": 2}, ramp())
    assert set(two[..., 0].unique().tolist()) == {0.0, 1.0}


def test_posterize_soft_is_smooth_and_monotone():
    x = ramp()
    soft = run("posterize", {"levels": 4}, x, soft=True)[0, :, 0]
    hard = run("posterize", {"levels": 4}, x)[0, :, 0]
    assert (soft - hard).abs().max() > 0.01
    assert (soft[1:] - soft[:-1]).min() >= -1e-6
    assert len(soft.unique()) > len(hard.unique())


# ---------------------------------------------------------------- gradient map, colormap


def test_gradient_map_stops():
    p = {"shadows": "#102030", "mids": "#80c040", "highlights": "#f0e0d0", "amount": 1.0}
    for grey, want in ((0.0, "#102030"), (0.5, "#80c040"), (1.0, "#f0e0d0")):
        out = run("gradient_map", p, flat((grey,) * 3, a=0.8))[0, 0]
        rgb = [int(want[i : i + 2], 16) / 255 * 0.8 for i in (1, 3, 5)]
        assert out[:3].tolist() == pytest.approx(rgb, abs=1e-4) and out[3] == pytest.approx(0.8)


def test_ends_of_the_map():
    assert torch.allclose(run_cmap({"map": "viridis"}, flat((0.0, 0.0, 0.0)))[0, 0, :3], hexrgb("#440154"), atol=1e-3)
    assert torch.allclose(run_cmap({"map": "viridis"}, flat((1.0, 1.0, 1.0)))[0, 0, :3], hexrgb("#fde725"), atol=1e-3)
    assert torch.allclose(run_cmap({"map": "viridis", "reverse": True}, flat((1.0, 1.0, 1.0)))[0, 0, :3], hexrgb("#440154"), atol=1e-3)


def test_reads_the_chosen_channel_and_keeps_opacity():
    out = run_cmap({"map": "magma", "of": "red"}, flat((1.0, 0.0, 0.0), a=0.5))
    assert torch.allclose(out[0, 0], torch.cat([hexrgb("#fcfdbf") * 0.5, torch.tensor([0.5])]), atol=1e-3)


# ---------------------------------------------------------------- dither, vignette


def test_dither_two_levels_only_and_keeps_average():
    out = run("dither", {"levels": 2}, flat((0.5, 0.5, 0.5)))
    assert set(out[..., :3].unique().tolist()) == {0.0, 1.0}
    assert out[..., 0].mean().item() == pytest.approx(0.5, abs=0.08)


def test_dither_extremes():
    assert run("dither", {}, flat((0, 0, 0)))[..., :3].max() == 0
    assert run("dither", {}, flat((1, 1, 1)))[..., :3].min() == 1


def test_vignette_dark_edges_clear_centre():
    x = flat((1, 1, 1), a=0.9)
    out = run("vignette", {}, x)
    assert (out[32, 48] - x[32, 48]).abs().max() < 1e-5
    assert out[0, 0, 0] < 0.5 and out[0, 0, 3] == pytest.approx(0.9)
    assert (run("vignette", {"amount": 0.0}, x) - x).abs().max() < 1e-6


def test_vignette_centre_moves_with_layer():
    x = flat((1, 1, 1))
    a = run("vignette", {"centre": [0.8, 0.0]}, x, space(transform=Transform()))
    shifted = run("vignette", {"centre": [0.0, 0.0]}, x, space(transform=Transform(tx=0.8)))
    assert (a - shifted).abs().max() < 1e-4


# ---------------------------------------------------------------- brightness / contrast, colour balance


def test_brightness_contrast():
    x = noise_picture(24, 32, 5)
    assert torch.allclose(run("brightness_contrast", {"brightness": 0.0, "contrast": 0.0}, x), x, atol=1e-6)
    up = run("brightness_contrast", {"brightness": 0.5, "contrast": 0.0}, x)
    assert straight(up).mean() > straight(x).mean() and torch.equal(up[..., 3], x[..., 3])
    hi = run("brightness_contrast", {"brightness": 0.0, "contrast": 0.6}, x)
    assert straight(hi).std() > straight(x).std()
    lo = run("brightness_contrast", {"brightness": 0.0, "contrast": -0.6}, x)
    assert straight(lo).std() < straight(x).std()


def test_colour_balance():
    x = noise_picture(24, 32, 5)
    grey = {"shadows": "#808080", "midtones": "#808080", "highlights": "#808080"}
    assert torch.allclose(run("colour_balance", grey, x), x, atol=1e-6)
    warm = run("colour_balance", {**grey, "highlights": "#ff8000"}, x)
    s0, s1 = straight(x), straight(warm)
    bright = s0.mean(-1) > 0.7
    assert (s1[..., 0] - s0[..., 0])[bright].mean() > 0.05  # highlights pushed to red
    assert (s1[..., 2] - s0[..., 2])[bright].mean() < -0.05
    dark = s0.max(-1).values < 0.2
    assert (s1 - s0)[dark].abs().max() < (s1 - s0)[bright].abs().mean()  # shadows barely move
