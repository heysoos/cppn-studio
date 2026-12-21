import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.composite.compositor import composite_region, flatten, layer_rgba, padded, parse_hex
from cppn_studio.document.model import Canvas, Document, Effect, Mask, Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import EffectSpec
from cppn_studio.factory import new_cppn_layer, new_image_layer, random_document
from cppn_studio.net.coords import Region, canvas_region, iter_tiles
from cppn_studio.render.layer import RenderCancelled, render_layer

CANVAS = Canvas(40, 40)
REGION = canvas_region(CANVAS)
_counter = iter(range(10_000))


def _flat(ctx, tmp_path, rgb, alpha=255):
    """An image layer of one flat colour covering the (square) canvas."""
    path = tmp_path / f"flat{next(_counter)}.png"
    Image.fromarray(np.full((4, 4, 4), (*rgb, alpha), np.uint8)).save(path)
    return new_image_layer("flat", ctx.assets.add_file(path))


def test_single_opaque_layer_is_unchanged(ctx):
    layer = new_cppn_layer("a", 3, widths=[32, 16, 8], z_dim=4)
    out = composite_region(Document(CANVAS, [layer]), REGION, ctx)
    assert out.shape == (40, 40, 4)
    assert (out - render_layer(layer, CANVAS, REGION, ctx)).abs().max() <= 1e-6


def test_hidden_layers_are_skipped(ctx, tmp_path):
    bottom, top = _flat(ctx, tmp_path, (10, 200, 30)), _flat(ctx, tmp_path, (255, 255, 255))
    top.visible = False
    out = composite_region(Document(CANVAS, [bottom, top]), REGION, ctx)
    assert torch.equal(out, composite_region(Document(CANVAS, [bottom]), REGION, ctx))


def test_normal_at_half_opacity_mixes_evenly(ctx, tmp_path):
    top = _flat(ctx, tmp_path, (255, 255, 255))
    top.opacity = 0.5
    out = composite_region(Document(CANVAS, [_flat(ctx, tmp_path, (0, 0, 0)), top]), REGION, ctx)
    assert out[20, 20].tolist() == pytest.approx([0.5, 0.5, 0.5, 1.0], abs=0.01)


def test_half_opacity_over_nothing_keeps_colour_and_halves_alpha(ctx, tmp_path):
    top = _flat(ctx, tmp_path, (255, 0, 0))
    top.opacity = 0.5
    out = composite_region(Document(CANVAS, [top]), REGION, ctx)
    assert out[20, 20].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.5], abs=0.01)


def test_multiply_of_two_mid_greys(ctx, tmp_path):
    top = _flat(ctx, tmp_path, (128, 128, 128))
    top.blend = "multiply"
    out = composite_region(Document(CANVAS, [_flat(ctx, tmp_path, (128, 128, 128)), top]), REGION, ctx)
    assert out[20, 20].tolist() == pytest.approx([0.252, 0.252, 0.252, 1.0], abs=0.002)


def test_order_matters(ctx, tmp_path):
    red, blue = _flat(ctx, tmp_path, (255, 0, 0)), _flat(ctx, tmp_path, (0, 0, 255))
    a = composite_region(Document(CANVAS, [red, blue]), REGION, ctx)
    b = composite_region(Document(CANVAS, [blue, red]), REGION, ctx)
    assert a[20, 20].tolist() == pytest.approx([0, 0, 1, 1], abs=0.01)
    assert b[20, 20].tolist() == pytest.approx([1, 0, 0, 1], abs=0.01)


def test_blend_over_transparent_backdrop_shows_source(ctx, tmp_path):
    layer = _flat(ctx, tmp_path, (200, 100, 50))
    layer.blend = "multiply"
    out = composite_region(Document(CANVAS, [layer]), REGION, ctx)
    assert out[20, 20].tolist() == pytest.approx([200 / 255, 100 / 255, 50 / 255, 1.0], abs=0.01)


def test_blend_over_half_transparent_backdrop_follows_the_w3c_formula(ctx, tmp_path):
    bottom, top = _flat(ctx, tmp_path, (255, 255, 255), alpha=128), _flat(ctx, tmp_path, (128, 128, 128))
    top.blend = "multiply"
    out = composite_region(Document(CANVAS, [bottom, top]), REGION, ctx)
    ab, cs = 128 / 255, 128 / 255
    expected = (1 - ab) * cs + ab * (1.0 * cs)   # Cm; the top is opaque, so Co = Cm and alpha = 1
    assert out[20, 20].tolist() == pytest.approx([expected] * 3 + [1.0], abs=0.01)


def test_mask_scales_alpha(ctx, tmp_path):
    layer = _flat(ctx, tmp_path, (255, 0, 0))
    grey = tmp_path / "grey.png"
    Image.new("L", (4, 4), 128).save(grey)
    layer.mask = Mask(asset=ctx.assets.add_file(grey), transform=Transform())
    out = composite_region(Document(CANVAS, [layer]), REGION, ctx)
    assert out[20, 20].tolist() == pytest.approx([1.0, 0.0, 0.0, 128 / 255], abs=0.01)


def test_a_colour_effect_is_applied_before_blending(ctx, tmp_path):
    layer = _flat(ctx, tmp_path, (0, 0, 0))
    layer.effects = [Effect(id="i", kind="invert", params={"amount": 1.0})]
    out = composite_region(Document(CANVAS, [layer]), REGION, ctx)
    assert out[20, 20].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0], abs=0.01)


def test_empty_and_fully_transparent_documents_are_clean(ctx, tmp_path):
    hidden = _flat(ctx, tmp_path, (255, 0, 0))
    hidden.visible = False
    docs = (
        Document(CANVAS, []),
        Document(CANVAS, [_flat(ctx, tmp_path, (255, 0, 0), alpha=0)]),
        Document(CANVAS, [hidden]),
    )
    for doc in docs:
        out = composite_region(doc, REGION, ctx)
        assert out.shape == (40, 40, 4)
        assert not torch.isnan(out).any() and out.abs().max() == 0


def test_composite_tiled_equals_untiled(ctx):
    doc = random_document(300, 200, 3, seed=1, preset="tiny")
    region = canvas_region(doc.canvas)
    full = composite_region(doc, region, ctx)
    out = torch.zeros_like(full)
    for px0, py0, sub in iter_tiles(region, 64):
        out[py0 : py0 + sub.height, px0 : px0 + sub.width] = composite_region(doc, sub, ctx)
    assert (out - full).abs().max() <= 1e-4


def test_composite_can_be_cancelled(ctx):
    doc = random_document(300, 200, 2, seed=1, preset="tiny")
    ctx.chunk_px = 4096
    with pytest.raises(RenderCancelled):
        composite_region(doc, canvas_region(doc.canvas), ctx, should_cancel=lambda: True)


def test_flatten_over_white_and_colour():
    rgba = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.5]]])
    white = flatten(rgba, None)
    assert white.shape == (1, 3, 3)
    assert white[0, 0].tolist() == [1.0, 1.0, 1.0]
    assert white[0, 1].tolist() == [1.0, 0.0, 0.0]
    assert white[0, 2].tolist() == pytest.approx([0.5, 0.5, 0.5])
    assert flatten(rgba, "#0000ff")[0, 0].tolist() == pytest.approx([0.0, 0.0, 1.0])


def test_parse_hex():
    assert parse_hex("#ff8000") == pytest.approx((1.0, 128 / 255, 0.0))
    with pytest.raises(ValueError):
        parse_hex("blue")


def test_layer_rgba_without_opacity_keeps_full_alpha(ctx, tmp_path):
    layer = _flat(ctx, tmp_path, (255, 0, 0))
    layer.opacity = 0.3
    assert layer_rgba(layer, CANVAS, REGION, ctx)[20, 20, 3].item() == pytest.approx(0.3, abs=0.01)
    assert layer_rgba(layer, CANVAS, REGION, ctx, bake_opacity=False)[20, 20, 3].item() == pytest.approx(1.0, abs=0.01)


# --- layer effects ---


def _stub(monkeypatch, kind, reach, apply):
    spec = EffectSpec(kind=kind, label=kind, group="Stylise", help="", params=(), training="exact", local=False, picture="split")
    stubs = {**registry.effects(), kind: SimpleNamespace(SPEC=spec, REACH=reach, apply=apply)}
    monkeypatch.setattr(registry, "effects", lambda: stubs)


def _half(ctx, tmp_path):
    """An image layer, opaque red on its left half, transparent on the right."""
    px = np.zeros((4, 4, 4), np.uint8)
    px[:, :2] = (255, 0, 0, 255)
    path = tmp_path / f"half{next(_counter)}.png"
    Image.fromarray(px).save(path)
    return new_image_layer("half", ctx.assets.add_file(path))


def test_padded_grows_but_stops_at_the_canvas():
    whole = canvas_region(CANVAS)
    assert padded(whole, 0.1, CANVAS) == (whole, (0, 0, 0, 0))
    inner = Region(-0.5, -0.5, 0.5, 0.5, 20, 20)  # 0.05 per pixel
    big, crop = padded(inner, 0.1, CANVAS)  # 0.1 * 2 / 0.05 = 4 pixels
    assert crop == (4, 4, 4, 4) and (big.width, big.height) == (28, 28)
    assert big.x0 == pytest.approx(-0.7) and big.y1 == pytest.approx(0.7)
    edge = Region(-1.0, -0.5, 0.0, 0.5, 20, 20)
    big, crop = padded(edge, 0.1, CANVAS)
    assert crop == (0, 4, 4, 4) and big.x0 == -1.0
    big, crop = padded(inner, math.inf, CANVAS)
    assert (big.x0, big.y0, big.x1, big.y1) == pytest.approx((-1, -1, 1, 1)) and (big.width, big.height) == (40, 40)
    assert crop == (10, 10, 10, 10)


def test_padded_measures_reach_against_the_short_side():
    portrait = Canvas(100, 200)  # x spans 1 canvas unit each side; 0.01 per pixel
    inner = Region(-0.2, -0.2, 0.2, 0.2, 40, 40)
    big, crop = padded(inner, 0.1, portrait)  # a tenth of the short side (100 px) = 10 px
    assert crop == (10, 10, 10, 10)


def test_effects_on_a_portrait_canvas_use_its_short_side(ctx, tmp_path, monkeypatch):
    import cppn_studio.composite.compositor as compositor_module

    layer = _half(ctx, tmp_path)
    layer.effects = [Effect(id="b", kind="blur")]
    spaces = []
    real = compositor_module.effected
    monkeypatch.setattr(compositor_module, "effected", lambda rgba, layer, fx, space, **k: spaces.append(space) or real(rgba, layer, fx, space, **k))
    portrait = Canvas(100, 200)
    layer_rgba(layer, portrait, canvas_region(portrait), ctx)
    assert spaces[0].px(0.5) == pytest.approx(50)


def test_layer_rgba_blurs(ctx, tmp_path):
    layer = _half(ctx, tmp_path)
    plain = layer_rgba(layer, CANVAS, REGION, ctx)
    layer.effects = [Effect(id="b", kind="blur", params={"radius": 0.05})]
    blurred = layer_rgba(layer, CANVAS, REGION, ctx)
    assert (blurred - plain).abs().max() > 0.05
    assert blurred[..., 3].sum().item() == pytest.approx(plain[..., 3].sum().item(), rel=0.01)


def test_effects_off(ctx, tmp_path):
    layer = _half(ctx, tmp_path)
    plain = layer_rgba(layer, CANVAS, REGION, ctx)
    layer.effects = [Effect(id="b", kind="blur", params={"radius": 0.05})]
    layer.effects_on = False
    assert torch.equal(layer_rgba(layer, CANVAS, REGION, ctx), plain)


def test_tiles_of_a_blurred_layer_match_the_whole(ctx, tmp_path):
    layer = _half(ctx, tmp_path)
    layer.effects = [Effect(id="b", kind="blur", params={"radius": 0.05})]
    whole = layer_rgba(layer, CANVAS, REGION, ctx)
    for px0, py0, sub in iter_tiles(REGION, 16):
        tile = layer_rgba(layer, CANVAS, sub, ctx)
        assert (tile - whole[py0 : py0 + sub.height, px0 : px0 + sub.width]).abs().max() <= 1e-4


def test_clip_uses_base_after_effects(ctx, tmp_path, monkeypatch):
    def choke(rgba, p, soft=False):
        out = rgba.clone()
        out[:, :20] = 0.0  # the base loses its left half
        return out

    _stub(monkeypatch, "choke", 0, choke)
    base, top = _flat(ctx, tmp_path, (0, 255, 0)), _flat(ctx, tmp_path, (255, 0, 0))
    base.effects = [Effect(id="c", kind="choke")]
    top.clip = True
    out = composite_region(Document(CANVAS, [base, top]), REGION, ctx)
    assert out[20, 5, 3].item() == 0.0 and out[20, 30, 3].item() == pytest.approx(1.0, abs=0.01)
    assert out[20, 30, :3].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=0.01)


def test_effects_run_in_chain_order(ctx, tmp_path, monkeypatch):
    def threshold(rgba, p, soft=False):
        return torch.cat([(rgba[..., :3] > 0.5).float() * rgba[..., 3:], rgba[..., 3:]], dim=-1)

    _stub(monkeypatch, "threshold", 0, threshold)
    layer = _flat(ctx, tmp_path, (102, 102, 102))  # 0.4 grey
    layer.effects = [Effect(id="t", kind="threshold")]
    assert layer_rgba(layer, CANVAS, REGION, ctx)[20, 20, :3].tolist() == [0.0, 0.0, 0.0]
    tone = Effect(id="e", kind="tone_curve", params={"curves": {"all": {"exposure": 1.0}}})
    layer.effects = [tone, Effect(id="t", kind="threshold")]  # 0.4 -> 0.8, so the threshold sees white
    assert layer_rgba(layer, CANVAS, REGION, ctx)[20, 20, :3].tolist() == [1.0, 1.0, 1.0]


def test_tiles_match_whole_on_a_scaled_layer(ctx, tmp_path):
    canvas = Canvas(80, 80)
    region = canvas_region(canvas)
    layer = _half(ctx, tmp_path)
    layer.transform = Transform(scale=3.0)
    layer.effects = [Effect(id="b", kind="blur", params={"radius": 0.05})]
    whole = layer_rgba(layer, canvas, region, ctx)
    for px0, py0, sub in iter_tiles(region, 16):
        tile = layer_rgba(layer, canvas, sub, ctx)
        assert (tile - whole[py0 : py0 + sub.height, px0 : px0 + sub.width]).abs().max() <= 1e-4


def test_unbounded_cache_lives_on_the_cpu(ctx, tmp_path, monkeypatch):
    _stub(monkeypatch, "mirror", "inf", lambda rgba, p, soft=False: rgba.flip(1))
    layer = _half(ctx, tmp_path)
    layer.effects = [Effect(id="m", kind="mirror")]
    cached = dataclasses.replace(ctx, effect_cache={})
    out = layer_rgba(layer, CANVAS, REGION, cached)
    assert len(cached.effect_cache) == 1
    assert all(v.device.type == "cpu" for v in cached.effect_cache.values())
    assert out.device == ctx.device


def test_training_unpremultiply_has_a_bounded_gradient_near_zero_alpha(monkeypatch):
    import cppn_studio.composite.compositor as compositor_module
    from cppn_studio.effects.base import Space

    leaf = torch.tensor([[[1e-7, 2e-7, 0.0, 1e-6], [0.2, 0.1, 0.05, 0.5]]], requires_grad=True)  # premultiplied
    monkeypatch.setattr(compositor_module, "apply_stack", lambda rgba, fx, space, training=False: leaf * 1.0)
    layer = SimpleNamespace()
    space = Space(Region(-1, -1, 1, 1, 2, 1), Transform())
    exact = compositor_module.effected(torch.zeros(1, 2, 4), layer, [], space)
    out = compositor_module.effected(torch.zeros(1, 2, 4), layer, [], space, training=True)
    assert torch.equal(out, exact)  # the values do not change
    out[..., :3].sum().backward()
    assert leaf.grad.abs().max() <= 1.01e3  # unbounded, it would be 1 / a = 1e6 and rgb / a^2 = 2e5 at the faint pixel
    assert leaf.grad[0, 1, 3].item() == pytest.approx(-(0.2 + 0.1 + 0.05) / 0.25)  # unchanged where alpha is not tiny
