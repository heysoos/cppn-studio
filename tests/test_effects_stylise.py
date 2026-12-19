"""The Stylise group: Grain, Pixelate, Halftone, Chromatic aberration; and the document grid they share."""

import pytest
import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, resolve
from cppn_studio.net.coords import Region

from effect_helpers import flat, noise_picture, run, space


def test_grain_deterministic_and_zero_is_identity():
    x = flat((0.5, 0.5, 0.5))
    a, b = run("grain", {}, x), run("grain", {}, x)
    assert torch.equal(a, b) and a[..., 0].std() > 0.01
    assert (run("grain", {"amount": 0.0}, x) - x).abs().max() < 1e-6


def test_grain_mean_stays_and_alpha_kept():
    x = flat((0.5, 0.5, 0.5), a=0.7)
    out = run("grain", {"amount": 0.3}, x)
    assert (out[..., 0] / 0.7).mean().item() == pytest.approx(0.5, abs=0.03)
    assert torch.equal(out[..., 3], x[..., 3])


def test_grain_colour_flag():
    x = flat((0.5, 0.5, 0.5))
    mono = run("grain", {"coloured": False}, x)
    col = run("grain", {"coloured": True}, x)
    assert torch.allclose(mono[..., 0], mono[..., 1]) and not torch.allclose(col[..., 0], col[..., 1])


def test_pixelate_cells_are_flat():
    x = noise_picture()
    out = run("pixelate", {"size": 0.1}, x)
    cell = 0.1 * 2 * 32  # px per unit is 32 on this region
    # every pixel in one cell shares its colour: count the distinct colours against the cells
    n = len({tuple(v) for v in out.reshape(-1, 4).tolist()})
    assert n <= (96 / cell + 2) * (64 / cell + 2)
    assert n > 100  # more than a few: it is the picture, not one colour


def test_halftone_dark_and_light():
    ink, paper = "#101010", "#f0f0e0"
    dark = run("halftone", {"ink": ink, "paper": paper, "size": 0.1}, flat((0, 0, 0)))
    light = run("halftone", {"ink": ink, "paper": paper, "size": 0.1}, flat((1, 1, 1)))
    assert dark[..., 0].mean() < 0.15 and light[..., 0].mean() > 0.85


def test_halftone_dots_grow_with_darkness():
    means = [run("halftone", {"size": 0.1}, flat((v,) * 3))[..., 0].mean().item() for v in (0.1, 0.5, 0.9)]
    assert means[0] < means[1] < means[2]


def test_halftone_soft_differs_but_close():
    x = flat((0.5, 0.5, 0.5))
    h, s = run("halftone", {"size": 0.1}, x), run("halftone", {"size": 0.1}, x, soft=True)
    assert 0 < (h - s).abs().max() and (h - s).abs().mean() < 0.1


def test_chromatic_flat_unchanged_and_zero_is_identity():
    x = flat((0.3, 0.6, 0.9), a=0.8)
    assert (run("chromatic_aberration", {}, x) - x).abs().max() < 1e-5
    y = noise_picture()
    assert (run("chromatic_aberration", {"shift": 0.0005}, y) - run("chromatic_aberration", {"shift": 0.0005}, y)).abs().max() == 0


def test_chromatic_red_and_blue_drift_apart():
    x = torch.zeros(64, 96, 4)
    x[:, 40:56] = 1.0  # a white bar
    out = run("chromatic_aberration", {"shift": 0.05, "angle": 0.0}, x)
    row = out[32]
    assert (row[:, 0] - row[:, 2]).abs().max() > 0.5
    assert torch.allclose(row[:, 1], x[32, :, 1], atol=1e-5)
    assert (out[..., :3] <= out[..., 3:] + 1e-5).all()


PAN = {
    "grain": {"amount": 0.5, "size": 0.01},
    "pixelate": {"size": 0.07},
    "halftone": {"size": 0.07},
    "dither": {"size": 0.02},
}


@pytest.mark.parametrize("kind", sorted(PAN))
@pytest.mark.parametrize("shift", [7, 13])
def test_pan_stability(kind, shift):
    big = noise_picture()
    sub = big[:, shift:].contiguous()
    mod = registry.effects()[kind]
    a = mod.apply(big, resolve(mod.SPEC, PAN[kind], space(96, 64)))
    sp = space(96 - shift, 64, x0=-1.5 + shift / 32)
    b = mod.apply(sub, resolve(mod.SPEC, PAN[kind], sp))
    m = 14
    assert (a[:, shift + m : -m] - b[:, m : -m]).abs().max() < 1e-4


@pytest.mark.parametrize("kind", ["grain", "pixelate", "halftone", "dither"])
def test_grid_effects_do_not_change_with_region_size(kind):
    """The same pixels, the same answer whatever the region's own corner: the grid is the document's."""
    big = noise_picture()
    mod = registry.effects()[kind]
    sp = space(96, 64)
    full = mod.apply(big, resolve(mod.SPEC, PAN.get(kind, {}), sp))
    crop = big[8:56, :].contiguous()
    sp2 = Space(Region(-1.5, -1.0 + 8 / 32, 1.5, 1.0 - 8 / 32, 96, 48), Transform())
    part = mod.apply(crop, resolve(mod.SPEC, PAN.get(kind, {}), sp2))
    assert (full[22:42, 14:-14] - part[14:34, 14:-14]).abs().max() < 1e-4


def test_resolve_gives_the_document_origin():
    mod = registry.effects()["grain"]
    assert resolve(mod.SPEC, {}, space())["doc_origin"] == pytest.approx((48.0, 32.0))
    assert resolve(mod.SPEC, {}, space(89, 64, x0=-1.5 + 7 / 32))["doc_origin"] == pytest.approx((41.0, 32.0))
