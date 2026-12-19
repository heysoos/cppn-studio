import math

import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, resolve

from test_effects import ref_image, space_for


def run(kind, params, x, space=None):
    mod = registry.effects()[kind]
    space = space or space_for(x.shape[1], x.shape[0])
    return mod.apply(x, resolve(mod.SPEC, params, space))


def noise(h=48, w=64):
    g = torch.Generator().manual_seed(3)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x


def test_twirl_angle_zero_is_identity():
    x = ref_image()
    assert (run("twirl", {"angle": 0.0}, x) - x).abs().max() < 1e-5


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
