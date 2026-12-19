"""Levels, Posterize, Gradient map, Dither, Vignette, Grain, Emboss, Pixelate, Halftone, Chromatic aberration."""

import pytest
import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, resolve
from cppn_studio.net.coords import Region

NEW = ["levels", "posterize", "gradient_map", "dither", "vignette", "grain", "emboss", "pixelate", "halftone", "chromatic_aberration"]


def space(w=96, h=64, x0=-1.5, x1=1.5, transform=None):
    return Space(Region(x0, -1.0, x1, 1.0, w, h), transform or Transform())


def run(kind, params, x, sp=None, soft=False):
    mod = registry.effects()[kind]
    return mod.apply(x, resolve(mod.SPEC, params, sp or space(x.shape[1], x.shape[0])), soft)


def flat(rgb, a=1.0, h=64, w=96):
    x = torch.zeros(h, w, 4)
    x[..., :3] = torch.tensor(rgb) * a
    x[..., 3] = a
    return x


def ramp(h=64, w=96):
    g = torch.linspace(0, 1, w).expand(h, w)
    return torch.stack([g, g, g, torch.ones_like(g)], dim=-1)


def noise_picture(h=64, w=96, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x


def test_all_present_with_the_right_marks():
    effs = registry.effects()
    for k in NEW:
        assert k in effs
    assert effs["dither"].SPEC.training == "skip"
    assert effs["posterize"].SPEC.training == "soft" and effs["halftone"].SPEC.training == "soft"
    for k in ("levels", "gradient_map", "vignette", "grain", "emboss", "pixelate", "chromatic_aberration"):
        assert effs[k].SPEC.training == "exact"
    for k in ("levels", "posterize", "gradient_map", "dither", "vignette", "grain"):
        assert effs[k].SPEC.local
    for k in ("emboss", "pixelate", "halftone", "chromatic_aberration"):
        assert not effs[k].SPEC.local and effs[k].REACH != 0


@pytest.mark.parametrize("kind", NEW)
def test_icon_is_scaled_group(kind):
    svg = (registry.folder_of(kind) / "icon.svg").read_text()
    assert 'stroke-width="1.6"' in svg and 'transform="scale(0.875)"' in svg


# ---- levels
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


# ---- posterize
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


# ---- gradient map
def test_gradient_map_stops():
    p = {"shadows": "#102030", "mids": "#80c040", "highlights": "#f0e0d0", "amount": 1.0}
    for grey, want in ((0.0, "#102030"), (0.5, "#80c040"), (1.0, "#f0e0d0")):
        out = run("gradient_map", p, flat((grey,) * 3, a=0.8))[0, 0]
        rgb = [int(want[i : i + 2], 16) / 255 * 0.8 for i in (1, 3, 5)]
        assert out[:3].tolist() == pytest.approx(rgb, abs=1e-4) and out[3] == pytest.approx(0.8)


def test_gradient_map_amount_zero_is_identity():
    x = noise_picture()
    assert (run("gradient_map", {"amount": 0.0}, x) - x).abs().max() < 1e-5


# ---- dither
def test_dither_two_levels_only_and_keeps_average():
    out = run("dither", {"levels": 2}, flat((0.5, 0.5, 0.5)))
    assert set(out[..., :3].unique().tolist()) == {0.0, 1.0}
    assert out[..., 0].mean().item() == pytest.approx(0.5, abs=0.08)


def test_dither_extremes():
    assert run("dither", {}, flat((0, 0, 0)))[..., :3].max() == 0
    assert run("dither", {}, flat((1, 1, 1)))[..., :3].min() == 1


# ---- vignette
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


# ---- grain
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


# ---- emboss
def test_emboss_flat_picture_is_grey():
    out = run("emboss", {}, flat((0.2, 0.9, 0.4), a=0.8))
    assert out[..., :3].std() < 1e-3 and out[0, 0, 0].item() == pytest.approx(0.5 * 0.8, abs=1e-4)


def test_emboss_light_direction_flips_relief():
    x = ramp()
    a = run("emboss", {"angle": 0.0}, x)[32, 48, 0].item()
    b = run("emboss", {"angle": 3.14159265}, x)[32, 48, 0].item()
    assert a > 0.5 > b and a + b == pytest.approx(1.0, abs=1e-3)


# ---- pixelate
def test_pixelate_cells_are_flat():
    x = noise_picture()
    out = run("pixelate", {"size": 0.1}, x)
    cell = 0.1 * 2 * 32  # px per unit is 32 on this region
    # every pixel in one cell shares its colour: count the distinct colours against the cells
    n = len({tuple(v) for v in out.reshape(-1, 4).tolist()})
    assert n <= (96 / cell + 2) * (64 / cell + 2)
    assert n > 100  # more than a few: it is the picture, not one colour


# ---- halftone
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


# ---- chromatic aberration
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


# ---- everything that sits on the document grid keeps still when the view pans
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
