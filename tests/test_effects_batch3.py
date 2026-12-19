"""Painterly, Outline, Drop shadow, Glow, Ripple, Polar and Repeat: what each promises."""

import math

import pytest
import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, pixel_centres, resolve, sample_at

from test_effects import ref_image, space_for

NEW = ("painterly", "outline", "drop_shadow", "glow", "ripple", "polar", "repeat")


def run(kind, params, x, space=None, soft=False):
    mod = registry.effects()[kind]
    space = space or space_for(x.shape[1], x.shape[0])
    return mod.apply(x, resolve(mod.SPEC, params, space), soft)


def noise(h=48, w=64, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x


def square(h=48, w=64, colour=(0.2, 0.6, 0.9)):
    """An opaque square (rows 16..32, cols 24..40) on transparency."""
    x = torch.zeros(h, w, 4)
    x[16:32, 24:40] = torch.tensor([*colour, 1.0])
    return x


@pytest.mark.parametrize("kind", NEW)
def test_registered(kind):
    assert kind in registry.effects()


def test_groups_and_marks():
    fx = registry.effects()
    assert {k: fx[k].SPEC.group for k in NEW} == {
        "painterly": "Blur", "outline": "Shape", "drop_shadow": "Shape", "glow": "Shape",
        "ripple": "Distort", "polar": "Distort", "repeat": "Distort",
    }
    assert fx["painterly"].SPEC.training == "soft" and fx["painterly"].SPEC.training_note
    for k in NEW[1:]:
        assert fx[k].SPEC.training == "exact"
    for k in ("ripple", "polar", "repeat"):
        assert registry.is_warp(k)
    assert fx["repeat"].REACH == "inf" and fx["polar"].REACH == "inf"


# ---------------------------------------------------------------- the warps


@pytest.mark.parametrize("kind", ["ripple", "polar", "repeat"])
def test_apply_is_built_from_warp(kind):
    mod = registry.effects()[kind]
    x = noise()
    space = Space(space_for().region, Transform(tx=0.1, ty=-0.05, rotation=0.4, scale=1.3))
    p = resolve(mod.SPEC, {}, space)
    want = sample_at(x, *mod.warp(*pixel_centres(x), p))
    assert torch.allclose(mod.apply(x, p), want, atol=1e-6)


@pytest.mark.parametrize("shape", ["Waves", "Rings"])
def test_ripple_zero_amount_is_identity(shape):
    x = noise()
    assert (run("ripple", {"amount": 0.0, "shape": shape}, x) - x).abs().max() < 1e-5


def test_ripple_moves_no_further_than_its_reach():
    mod = registry.effects()["ripple"]
    space = space_for()
    for shape in ("Waves", "Rings"):
        p = resolve(mod.SPEC, {"amount": 0.05, "shape": shape}, space)
        xs, ys = pixel_centres(noise())
        wx, wy = mod.warp(xs, ys, p)
        moved = ((wx - xs) ** 2 + (wy - ys) ** 2).sqrt().max().item()
        assert 0 < moved <= space.px(1.5 * 0.05) + 1e-4


def test_ripple_rings_move_along_the_radius():
    mod = registry.effects()["ripple"]
    space = space_for()
    p = resolve(mod.SPEC, {"shape": "Rings", "amount": 0.05, "centre": [0.2, 0.1]}, space)
    cx, cy = p["centre"]
    xs, ys = torch.tensor([cx + 7.0, cx - 3.0]), torch.tensor([cy + 2.0, cy + 9.0])
    wx, wy = mod.warp(xs, ys, p)
    cross = (xs - cx) * (wy - cy) - (ys - cy) * (wx - cx)
    assert cross.abs().max() < 1e-4


def test_polar_maps_the_square_round_the_centre():
    """The square of side 2R about the centre wraps round: its top edge to the centre, its bottom to the circle of radius R."""
    mod = registry.effects()["polar"]
    space = space_for()
    p = resolve(mod.SPEC, {"centre": [0.1, -0.1], "radius": 0.5}, space)
    cx, cy = p["centre"]
    R = p["radius"]
    # straight down (along +rows, a quarter turn from the angle's direction), at r = R / 2
    wx, wy = mod.warp(torch.tensor([cx]), torch.tensor([cy + R / 2]), p)
    assert wx.item() == pytest.approx(cx + R / 2, abs=1e-4) and wy.item() == pytest.approx(cy, abs=1e-4)
    # at the circle of radius R, straight right (angle 0): the middle of the bottom edge
    wx, wy = mod.warp(torch.tensor([cx + R]), torch.tensor([cy]), p)
    assert wx.item() == pytest.approx(cx, abs=1e-4) and wy.item() == pytest.approx(cy + R, abs=1e-4)
    # near the centre: the top edge
    wx, wy = mod.warp(torch.tensor([cx + 1e-3]), torch.tensor([cy]), p)
    assert wy.item() == pytest.approx(cy - R, abs=1e-2)


def test_repeat_tiles_repeat():
    mod = registry.effects()["repeat"]
    space = space_for()
    p = resolve(mod.SPEC, {"size": 0.5, "centre": [0.05, 0.0]}, space)
    s = p["size"]
    xs = torch.tensor([10.3, 20.7, 33.1])
    ys = torch.tensor([5.2, 17.9, 40.4])
    a = mod.warp(xs, ys, p)
    b = mod.warp(xs + s, ys - 2 * s, p)
    assert torch.allclose(a[0], b[0], atol=1e-3) and torch.allclose(a[1], b[1], atol=1e-3)
    cx, cy = p["centre"]
    assert ((a[0] - cx).abs() <= s / 2 + 1e-4).all() and ((a[1] - cy).abs() <= s / 2 + 1e-4).all()


def test_repeat_mirror_flips_every_other_tile():
    mod = registry.effects()["repeat"]
    p = resolve(mod.SPEC, {"size": 0.5, "mirror": True}, space_for())
    cx, cy = p["centre"]
    s = p["size"]
    # either side of a tile edge reads the same place
    for d in (0.7, 2.3):
        left = mod.warp(torch.tensor([cx + s / 2 - d]), torch.tensor([cy + 1.0]), p)
        right = mod.warp(torch.tensor([cx + s / 2 + d]), torch.tensor([cy + 1.0]), p)
        assert left[0].item() == pytest.approx(right[0].item(), abs=1e-4)


def test_repeat_one_tile_over_everything_is_close_to_identity_in_the_middle():
    x = noise()
    out = run("repeat", {"size": 2.0}, x)  # one tile of the whole short side, centred
    assert (out[10:38, 10:54] - x[10:38, 10:54]).abs().max() < 1e-5


# ---------------------------------------------------------------- alpha and shape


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


def test_glow_off_is_identity():
    x = ref_image()
    assert (run("glow", {"strength": 0.0}, x) - x).abs().max() < 1e-6
    assert (run("glow", {"threshold": 1.0}, x) - x).abs().max() < 1e-6


def test_glow_spreads_light_round_bright_parts():
    x = torch.zeros(48, 64, 4)
    x[22:26, 30:34] = 1.0
    out = run("glow", {"radius": 0.1, "threshold": 0.5, "strength": 4.0, "colour": "#ffffff"}, x)
    assert out[24, 38, 3] > 0.05 and out[24, 38, 0] > 0.05  # light past the bright square
    assert out[2, 2, 3] < 1e-3  # but not far off
    assert (out[..., :3] <= out[..., 3:] + 1e-5).all()


# ---------------------------------------------------------------- painterly


def test_painterly_keeps_a_constant_picture():
    x = torch.zeros(48, 64, 4) + torch.tensor([0.2, 0.3, 0.1, 0.6])
    for soft in (False, True):
        assert (run("painterly", {"radius": 0.2}, x, soft=soft) - x).abs().max() < 1e-5


def test_painterly_keeps_edges_that_blur_would_soften():
    x = torch.zeros(48, 64, 4)
    x[..., 3] = 1.0
    x[:, 32:, :3] = 1.0  # a hard step from black to white
    out = run("painterly", {"radius": 0.15}, x)  # 7 px
    blurred = run("blur", {"radius": 0.05}, x)
    row = 24
    assert (out[row, 28:36, 0] - x[row, 28:36, 0]).abs().max() < 0.02
    assert (blurred[row, 28:36, 0] - x[row, 28:36, 0]).abs().max() > 0.2


def test_painterly_flattens_noise():
    x = noise()
    out = run("painterly", {"radius": 0.1}, x)
    assert out[..., :3].std() < 0.8 * x[..., :3].std()


def test_painterly_soft_is_close_to_hard_and_has_gradients_through_the_choice():
    x = noise().requires_grad_(True)
    hard = run("painterly", {"radius": 0.1}, x)
    soft = run("painterly", {"radius": 0.1}, x, soft=True)
    assert (hard - soft).abs().mean() < 0.05
    soft.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_painterly_large_radius_is_bounded():
    """Far past six taps a side the taps spread out, so the cost stays bounded and the reach is kept."""
    mod = registry.effects()["painterly"]
    space = Space(space_for(96, 96).region, Transform(scale=3.0))
    p = resolve(mod.SPEC, {"radius": 0.05}, space)
    assert p["radius"] > 6
    base = noise(96, 96)
    bumped = base.clone()
    bumped[48, 48] = torch.tensor([0.5, 0.5, 0.5, 1.0])
    diff = (mod.apply(base, p) - mod.apply(bumped, p)).abs().amax(-1)
    ys, xs = torch.nonzero(diff > 1e-6, as_tuple=True)
    assert torch.maximum((ys - 48).abs(), (xs - 48).abs()).max().item() <= math.ceil(p["radius"]) + 1
