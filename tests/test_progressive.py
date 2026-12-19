import pytest
import torch

from cppn_studio.document.model import Canvas
from cppn_studio.factory import new_cppn_layer, new_image_layer
from cppn_studio.net.coords import Region, canvas_region
from cppn_studio.render.layer import RenderCancelled, render_layer
from cppn_studio.render.progressive import FIRST_PASS_BUDGET_S, plan_passes, render_progressive

R = Region(-1, -1, 1, 1, 1600, 1000)


def test_budget_is_forty_milliseconds():
    assert FIRST_PASS_BUDGET_S == 0.04


def test_fast_network_gets_one_full_pass():
    assert plan_passes(R, 1e9) == [R]


def test_slow_network_gets_a_small_first_pass():
    first, last = plan_passes(R, 5e6)  # 200k px fit the budget -> factor 4
    assert (first.width, first.height) == (400, 250) and last == R
    assert (first.x0, first.x1, first.y0, first.y1) == (R.x0, R.x1, R.y0, R.y1)


def test_very_slow_network_is_capped_at_factor_8():
    first, last = plan_passes(R, 1e3)
    assert (first.width, first.height) == (200, 125) and last == R


def test_odd_sizes_round_up_and_never_reach_zero():
    first, _ = plan_passes(Region(-1, -1, 1, 1, 13, 5), 1.0)
    assert (first.width, first.height) == (2, 1)


def test_render_progressive_yields_each_pass(ctx):
    canvas = Canvas(160, 100)
    region = canvas_region(canvas)
    layer = new_cppn_layer("a", 3, widths=[32, 16, 8], z_dim=4)
    passes = list(render_progressive(layer, canvas, region, ctx, pixels_per_sec=1e5))
    planned = plan_passes(region, 1e5)
    assert len(planned) == 2
    assert [tuple(p.shape) for p in passes] == [(r.height, r.width, 4) for r in planned]
    assert torch.equal(passes[-1], render_layer(layer, canvas, region, ctx))


def test_image_layers_get_a_single_full_pass(ctx, tmp_path):
    from PIL import Image

    Image.new("RGB", (8, 8), (255, 0, 0)).save(tmp_path / "red.png")
    layer = new_image_layer("img", ctx.assets.add_file(tmp_path / "red.png"))
    canvas = Canvas(160, 100)
    passes = list(render_progressive(layer, canvas, canvas_region(canvas), ctx, pixels_per_sec=1.0))
    assert len(passes) == 1 and tuple(passes[0].shape) == (100, 160, 4)


def test_render_progressive_can_be_cancelled(ctx):
    canvas = Canvas(160, 100)
    layer = new_cppn_layer("a", 3, widths=[32, 16, 8], z_dim=4)
    gen = render_progressive(layer, canvas, canvas_region(canvas), ctx, pixels_per_sec=1e5, should_cancel=lambda: True)
    with pytest.raises(RenderCancelled):
        next(gen)
