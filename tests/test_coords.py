import math

import pytest
import torch

from cppn_studio.document.model import Canvas, Transform
from cppn_studio.net.coords import (
    Region,
    canvas_region,
    iter_tiles,
    pixel_size,
    region_grid,
    subregion,
    to_layer_space,
)


def test_canvas_region_uses_aspect():
    r = canvas_region(Canvas(200, 100))
    assert (r.x0, r.x1, r.y0, r.y1, r.width, r.height) == (-2.0, 2.0, -1.0, 1.0, 200, 100)


def test_canvas_region_at_another_pixel_size_keeps_the_rectangle():
    r = canvas_region(Canvas(200, 100), 50, 25)
    assert (r.x0, r.x1, r.y0, r.y1, r.width, r.height) == (-2.0, 2.0, -1.0, 1.0, 50, 25)


def test_pixel_size():
    assert pixel_size(canvas_region(Canvas(200, 100))) == pytest.approx(0.02)


def test_grid_samples_pixel_centres(device):
    g = region_grid(canvas_region(Canvas(200, 100)), device)
    assert g.shape == (100, 200, 2) and g.dtype == torch.float32
    assert g[0, 0].tolist() == pytest.approx([-1.99, -0.99])
    assert g[-1, -1].tolist() == pytest.approx([1.99, 0.99])


def test_subregion_is_a_pixel_aligned_window(device):
    region = canvas_region(Canvas(300, 200))
    sub = subregion(region, 37, 20, 64, 48)
    assert (sub.width, sub.height) == (64, 48)
    full = region_grid(region, device)
    assert (region_grid(sub, device) - full[20:68, 37:101]).abs().max() <= 1e-6


def test_tiles_reassemble_to_the_full_grid(device):
    region = canvas_region(Canvas(300, 200))
    full = region_grid(region, device)
    out = torch.zeros_like(full)
    for px0, py0, sub in iter_tiles(region, 64):
        out[py0 : py0 + sub.height, px0 : px0 + sub.width] = region_grid(sub, device)
    assert (out - full).abs().max() <= 1e-6


def test_tiles_cover_exactly_once():
    region = canvas_region(Canvas(300, 200))
    tiles = list(iter_tiles(region, 64))
    assert len(tiles) == 5 * 4
    assert [(px0, py0) for px0, py0, _ in tiles[:6]] == [(0, 0), (64, 0), (128, 0), (192, 0), (256, 0), (0, 64)]
    covered = torch.zeros(200, 300, dtype=torch.int32)
    for px0, py0, sub in tiles:
        covered[py0 : py0 + sub.height, px0 : px0 + sub.width] += 1
    assert (covered == 1).all()
    assert tiles[4][2].width == 300 - 256 and tiles[-1][2].height == 200 - 192


def test_to_layer_space():
    xy = torch.tensor([[1.0, 2.0]])
    out = to_layer_space(xy, Transform(tx=1.0, ty=0.0, rotation=math.pi / 2, scale=2.0))
    assert out[0].tolist() == pytest.approx([1.0, 0.0], abs=1e-6)


def test_identity_transform_changes_nothing(device):
    g = region_grid(Region(-1, -1, 1, 1, 8, 8), device)
    assert torch.equal(to_layer_space(g, Transform()), g)


def test_to_layer_space_keeps_grid_shape(device):
    g = region_grid(Region(-1, -1, 1, 1, 8, 6), device)
    assert to_layer_space(g, Transform(tx=0.3, rotation=0.4, scale=1.7)).shape == (6, 8, 2)


def test_local_affine_matches_to_layer_space_and_composes():
    from cppn_studio.net.coords import compose_affine, local_affine

    t = Transform(tx=1.0, ty=0.0, rotation=math.pi / 2, scale=2.0)
    a, b, c, d, e, f = local_affine(t)
    x, y = 1.0, 2.0
    assert (a * x + c * y + e, b * x + d * y + f) == pytest.approx((1.0, 0.0), abs=1e-9)
    assert local_affine(Transform()) == pytest.approx([1, 0, 0, 1, 0, 0])

    g = torch.tensor([[0.3, -0.7], [1.2, 0.4]], dtype=torch.float64)
    u = Transform(tx=-0.2, ty=0.5, rotation=0.3, scale=0.7)
    m = compose_affine(local_affine(u), local_affine(t))  # t first, then u
    want = to_layer_space(to_layer_space(g, t), u)
    got = torch.stack([m[0] * g[:, 0] + m[2] * g[:, 1] + m[4], m[1] * g[:, 0] + m[3] * g[:, 1] + m[5]], dim=1)
    assert torch.allclose(got, want, atol=1e-9)
