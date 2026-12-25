"""The Distort group: Twirl, Mirror, Ripple, Polar and Repeat."""

import json
import math

import pytest
import torch

from cppn_studio.app.session import _same_picture
from cppn_studio.document.model import Canvas, Document, Effect, FillLayer, Transform
from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, pixel_centres, resolve, sample_at

from effect_helpers import space_for


def run(kind, params, x, space=None, soft=False):
    mod = registry.effects()[kind]
    space = space or space_for(x.shape[1], x.shape[0])
    return mod.apply(x, resolve(mod.SPEC, params, space), soft)


def noise(h=48, w=64, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x


def test_twirl_leaves_pixels_beyond_the_radius():
    x = noise()
    space = space_for()
    out = run("twirl", {"radius": 0.3}, x, space)
    r_px = space.px(0.3)
    cols, rows = torch.meshgrid(torch.arange(64).float() + 0.5, torch.arange(48).float() + 0.5, indexing="xy")
    far = ((cols - 32) ** 2 + (rows - 24) ** 2).sqrt() > r_px + 1
    assert far.any() and (out - x).abs().amax(-1)[far].max() < 1e-6
    assert (out - x).abs().max() > 0.05


def _bilinear(x, sx, sy):
    """x read at continuous pixel coordinates (pixel centres at +0.5), clamped at the edges."""
    h, w = x.shape[:2]
    u, v = sx - 0.5, sy - 0.5
    u0, v0 = math.floor(u), math.floor(v)
    fu, fv = u - u0, v - v0

    def at(c, r):
        return x[min(max(r, 0), h - 1), min(max(c, 0), w - 1)]

    return (
        at(u0, v0) * (1 - fu) * (1 - fv) + at(u0 + 1, v0) * fu * (1 - fv)
        + at(u0, v0 + 1) * (1 - fu) * fv + at(u0 + 1, v0 + 1) * fu * fv
    )


def _canvas_to_px(space, x, y):
    r = space.region
    return (x - r.x0) / ((r.x1 - r.x0) / r.width), (y - r.y0) / ((r.y1 - r.y0) / r.height)


def _twirled(x, px, py, cx, cy, radius, angle):
    """The twirl's definition at pixel centre (px, py): sample at c + rot(-theta)(p - c)."""
    dx, dy = px - cx, py - cy
    r = math.hypot(dx, dy)
    if r >= radius:
        return x[int(py), int(px)]
    t = angle * (1 - r / radius) ** 2
    return _bilinear(x, cx + dx * math.cos(t) + dy * math.sin(t), cy - dx * math.sin(t) + dy * math.cos(t))


def test_twirl_turns_a_pixel_by_the_expected_angle():
    x = noise()
    space = space_for()
    out = run("twirl", {"angle": 2.0, "radius": 0.5}, x, space)
    for c, r in ((44, 30), (20, 10), (31, 40)):
        want = _twirled(x, c + 0.5, r + 0.5, 32, 24, space.px(0.5), 2.0)
        assert (out[r, c] - want).abs().max() < 1e-4


def test_twirl_on_a_transformed_layer_follows_the_layer():
    """Centre, radius and the turn all follow the layer's placement (through Space)."""
    x = noise()
    t = Transform(tx=0.2, ty=-0.1, rotation=0.5, scale=1.5)
    space = Space(space_for().region, t)
    out = run("twirl", {"centre": [0.3, -0.2], "angle": 3.0, "radius": 0.4}, x, space)
    cx_c = t.tx + t.scale * (math.cos(t.rotation) * 0.3 + math.sin(t.rotation) * 0.2)
    cy_c = t.ty + t.scale * (math.sin(t.rotation) * 0.3 - math.cos(t.rotation) * 0.2)
    cx, cy = _canvas_to_px(space, cx_c, cy_c)
    radius = 0.4 * t.scale * 48  # a size is a share of the short side, which is 48 pixels here
    inside = 0
    for c in range(0, 64, 5):
        for r in range(0, 48, 5):
            want = _twirled(x, c + 0.5, r + 0.5, cx, cy, radius, 3.0)
            assert (out[r, c] - want).abs().max() < 1e-4
            inside += math.hypot(c + 0.5 - cx, r + 0.5 - cy) < radius
    assert inside > 5


def test_mirror_n1_is_a_left_right_mirror_image():
    x = noise()
    out = run("mirror", {}, x)
    assert (out[:, 32:] - x[:, :32].flip(1)).abs().max() < 1e-5
    assert (out[:, :32] - x[:, :32]).abs().max() < 1e-5


def test_mirror_n4_is_invariant_under_quarter_turns():
    x = noise(64, 64)
    out = run("mirror", {"segments": 4}, x)
    assert (out[:, :] - out.rot90(1, (0, 1))).abs().max() < 2 / 255
    assert (out - x).abs().max() > 0.1


def test_mirror_on_a_transformed_layer_follows_the_layer():
    x = noise()
    t = Transform(tx=0.2, ty=-0.1, rotation=0.5, scale=1.5)
    space = Space(space_for().region, t)
    a = 0.3
    out = run("mirror", {"centre": [0.3, -0.2], "angle": a}, x, space)
    cx_c = t.tx + t.scale * (math.cos(t.rotation) * 0.3 + math.sin(t.rotation) * 0.2)
    cy_c = t.ty + t.scale * (math.sin(t.rotation) * 0.3 - math.cos(t.rotation) * 0.2)
    cx, cy = _canvas_to_px(space, cx_c, cy_c)
    nx, ny = math.cos(a + t.rotation), math.sin(a + t.rotation)
    flipped = 0
    for c in range(0, 64, 3):
        for r in range(0, 48, 3):
            px, py = c + 0.5, r + 0.5
            d = (px - cx) * nx + (py - cy) * ny
            if d > 0:
                want = _bilinear(x, px - 2 * d * nx, py - 2 * d * ny)
                flipped += 1
            else:
                want = x[r, c]
            assert (out[r, c] - want).abs().max() < 1e-4
    assert flipped > 50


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


@pytest.mark.parametrize("direction, moves, stays", [("Horizontal", 0, 1), ("Vertical", 1, 0)])
def test_repeat_in_one_direction_leaves_the_other_whole(direction, moves, stays):
    mod = registry.effects()["repeat"]
    p = resolve(mod.SPEC, {"size": 0.3, "height": 0.2, "direction": direction}, space_for())
    at = [torch.tensor([1.3, 33.7, 61.2]), torch.tensor([2.1, 17.9, 46.4])]
    out = mod.warp(*at, p)
    assert torch.allclose(out[stays], at[stays], atol=1e-4)
    tile = p["size"] if direction == "Horizontal" else p["height"]
    assert ((out[moves] - p["centre"][moves]).abs() <= tile / 2 + 1e-4).all()


def test_repeat_tiles_can_be_wide_and_short():
    mod = registry.effects()["repeat"]
    p = resolve(mod.SPEC, {"size": 0.8, "height": 0.2}, space_for())
    assert p["height"] == pytest.approx(p["size"] / 4)
    xs, ys = torch.tensor([10.3, 20.7, 33.1]), torch.tensor([5.2, 17.9, 40.4])
    a, b = mod.warp(xs, ys, p), mod.warp(xs + p["size"], ys + 3 * p["height"], p)
    assert torch.allclose(a[0], b[0], atol=1e-3) and torch.allclose(a[1], b[1], atol=1e-3)


def test_repeat_is_square_until_its_height_is_set():
    """So one from before Height looks as it did."""
    mod = registry.effects()["repeat"]
    p = resolve(mod.SPEC, {"size": 0.3}, space_for())
    assert p["height"] == p["size"]
    big = registry.rebase_params(Effect(id="r", kind="repeat", params={"size": 0.3}), Transform(scale=2.0))
    assert big.params["size"] == big.params["height"] == pytest.approx(0.6)  # scaled once, not twice


def test_only_a_repeat_with_a_direction_or_a_height_needs_the_new_version():
    def written(params):
        layer = FillLayer(id="f", name="F", effects=[Effect(id="r", kind="repeat", params=params)])
        text = doc_to_json(Document(canvas=Canvas(64, 48), layers=[layer]))
        assert doc_from_json(text).layers[0].effects[0].params == params
        return json.loads(text)["schema"]

    for params in ({}, {"size": 0.3}, {"size": 0.3, "height": 0.3}, {"height": 0.5}, {"direction": "Both"}):
        assert written(params) < 16, params
    for params in ({"size": 0.3, "height": 0.5}, {"height": 0.1}, {"size": 0.3, "direction": "Vertical"}):
        assert written(params) == 16, params


def test_setting_a_repeats_height_is_a_change_of_picture():
    def doc(params):
        return {"layers": [{"effects": [{"id": "r", "kind": "repeat", "enabled": True, "params": params}]}]}

    assert _same_picture(doc({"size": 0.3}), doc({"size": 0.3, "height": 0.3}))
    assert not _same_picture(doc({"size": 0.3}), doc({"size": 0.3, "height": 0.5}))
