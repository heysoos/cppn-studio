import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.document.model import Canvas, ImageInputSpec, Mask, NetworkSpec, Transform
from cppn_studio.document.serialize import validate
from cppn_studio.factory import new_cppn_layer, new_image_layer, random_document
from cppn_studio.net.coords import Region, canvas_region, iter_tiles, subregion
from cppn_studio.net.cppn import CPPNNet, seeded_z
from cppn_studio.render.layer import (
    RenderCancelled,
    build_inputs,
    render_layer,
    render_mask,
    to_rgba,
)

CANVAS = Canvas(300, 200)
SQUARE = Canvas(100, 100)


def _layer(**kw):
    return new_cppn_layer("a", seed=3, widths=[32, 16, 8], z_dim=4, **kw)


def _png(path, arr):
    Image.fromarray(arr).save(path)
    return path


def _red_blue(ctx, tmp_path):
    arr = np.zeros((64, 64, 3), np.uint8)
    arr[:, :32, 0] = 255
    arr[:, 32:, 2] = 255
    return ctx.assets.add_file(_png(tmp_path / "rb.png", arr))


def _black_white(ctx, tmp_path):
    arr = np.zeros((64, 64), np.uint8)
    arr[:, 32:] = 255
    return ctx.assets.add_file(_png(tmp_path / "bw.png", arr))


def test_new_cppn_layer_fills_z_from_the_seed():
    layer = _layer()
    assert layer.z == seeded_z(3, 4) and layer.net.seed == 3 and layer.net.widths == [32, 16, 8]
    assert layer.kind == "cppn" and layer.name == "a"


def test_render_shape_dtype_and_range(ctx):
    out = render_layer(_layer(), CANVAS, canvas_region(CANVAS, 30, 20), ctx)
    assert out.shape == (20, 30, 4) and out.dtype == torch.float32
    assert out.min() >= 0 and out.max() <= 1 and out[..., :3].std() > 0


def test_tiled_equals_untiled(ctx):
    region = canvas_region(CANVAS)
    full = render_layer(_layer(), CANVAS, region, ctx)
    out = torch.zeros_like(full)
    for px0, py0, sub in iter_tiles(region, 64):
        out[py0 : py0 + sub.height, px0 : px0 + sub.width] = render_layer(_layer(), CANVAS, sub, ctx)
    assert (out - full).abs().max() <= 1e-4


def test_pixel_value_does_not_depend_on_region(ctx):
    region = canvas_region(CANVAS)
    full = render_layer(_layer(), CANVAS, region, ctx)
    part = render_layer(_layer(), CANVAS, subregion(region, 37, 20, 64, 64), ctx)
    assert (part - full[20:84, 37:101]).abs().max() <= 1e-4


def test_translation_moves_the_pattern(ctx):
    region = canvas_region(CANVAS)
    moved = _layer()
    moved.transform.tx = 0.5
    shifted = Region(region.x0 - 0.5, region.y0, region.x1 - 0.5, region.y1, region.width, region.height)
    a = render_layer(moved, CANVAS, region, ctx)
    b = render_layer(_layer(), CANVAS, shifted, ctx)
    assert (a - b).abs().max() <= 1e-4
    assert (a - render_layer(_layer(), CANVAS, region, ctx)).abs().max() > 1e-3


def test_scaling_the_layer_up_zooms_into_the_pattern(ctx):
    big = _layer()
    big.transform.scale = 2.0
    region = canvas_region(SQUARE)
    inner = Region(-0.5, -0.5, 0.5, 0.5, 100, 100)
    a = render_layer(big, SQUARE, region, ctx)
    b = render_layer(_layer(), SQUARE, inner, ctx)
    assert (a - b).abs().max() <= 1e-4


def test_build_inputs_order_and_values(ctx):
    spec = NetworkSpec(widths=[8], z_dim=2, coord_scale=2.0, inputs=["x", "r"])
    lxy = torch.tensor([[0.5, 1.0], [-1.5, 2.0]], device=ctx.device)
    out = build_inputs(spec, lxy, ctx, 1.0, 0.01)
    assert out.shape == (2, 2)
    assert out[0].tolist() == pytest.approx([1.0, (1.0 + 4.0) ** 0.5])
    assert out[1].tolist() == pytest.approx([-3.0, (9.0 + 16.0) ** 0.5])


def test_build_inputs_expressions_and_normalisation(ctx):
    spec = NetworkSpec(widths=[8], z_dim=2, coord_scale=1.0, inputs=["abs(x)", "sin(2*y)", "cos(0.5*r)"])
    lxy = torch.tensor([[-3.0, 4.0]], device=ctx.device)
    out = build_inputs(spec, lxy, ctx, 1.0, 0.01)
    assert out[0].tolist() == pytest.approx([3.0, float(np.sin(8.0)), float(np.cos(2.5))], abs=1e-5)
    spec = NetworkSpec(widths=[8], z_dim=2, coord_scale=1.0, inputs=["x*3 + 5"], normalize_inputs=True)
    edges = build_inputs(spec, torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]], device=ctx.device), ctx, 1.0, 0.01)
    assert edges[:, 0].tolist() == pytest.approx([-1.0, 1.0, 0.0], abs=1e-5)  # mapped to [-1, 1] over the unit square


def test_output_modes(ctx):
    region = canvas_region(CANVAS, 30, 20)
    assert (render_layer(_layer(output="rgb"), CANVAS, region, ctx)[..., 3] == 1).all()
    assert render_layer(_layer(output="rgb", alpha=True), CANVAS, region, ctx)[..., 3].std() > 0
    red = render_layer(_layer(output="mono", gradient=[(0.0, "#000000"), (1.0, "#ff0000")]), CANVAS, region, ctx)
    assert red[..., 1:3].abs().max() == 0 and red[..., 0].max() > 0 and (red[..., 3] == 1).all()
    assert (render_layer(_layer(output="hsv"), CANVAS, region, ctx)[..., 3] == 1).all()


def test_hsv_primary_colours():
    spec = NetworkSpec(output="hsv")
    from cppn_studio.render.colour_space import HUE_SCALE

    turns = torch.tensor([0.0, 1 / 3, 2 / 3, 0.5, 1 + 1 / 3])  # the network's hue is in its own units: HUE_SCALE turns each
    raw = torch.stack([turns / HUE_SCALE, torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0]), torch.tensor([1.0, 1.0, 1.0, 0.7, 1.0])], dim=1)
    out = to_rgba(raw, spec)
    assert out[4].tolist() == pytest.approx(out[1].tolist(), abs=1e-4)  # periodic
    assert out[0].tolist() == pytest.approx([1, 0, 0, 1], abs=1e-5)
    assert out[1].tolist() == pytest.approx([0, 1, 0, 1], abs=1e-5)
    assert out[2].tolist() == pytest.approx([0, 0, 1, 1], abs=1e-5)
    assert out[3].tolist() == pytest.approx([0.7, 0.7, 0.7, 1], abs=1e-5)


def test_mono_gradient_interpolates_between_stops():
    spec = NetworkSpec(output="mono", gradient=[(0.0, "#000000"), (0.5, "#ff0000"), (1.0, "#ffffff")])
    out = to_rgba(torch.tensor([[0.0], [0.25], [0.5], [0.75], [1.0]]), spec)
    assert out[1].tolist() == pytest.approx([0.5, 0, 0, 1], abs=1e-5)
    assert out[2].tolist() == pytest.approx([1, 0, 0, 1], abs=1e-5)
    assert out[3].tolist() == pytest.approx([1, 0.5, 0.5, 1], abs=1e-5)
    assert out[4].tolist() == pytest.approx([1, 1, 1, 1], abs=1e-5)


def test_oom_halves_the_chunk_and_succeeds(ctx, monkeypatch):
    region = canvas_region(CANVAS)
    expected = render_layer(_layer(), CANVAS, region, ctx)
    real_forward = CPPNNet.forward
    sizes = []

    def picky(self, inputs, z):
        sizes.append(inputs.shape[0])
        if inputs.shape[0] > 10000:
            raise torch.OutOfMemoryError("simulated")
        return real_forward(self, inputs, z)

    monkeypatch.setattr(CPPNNet, "forward", picky)
    ctx.chunk_px = 40000
    out = render_layer(_layer(), CANVAS, region, ctx)
    assert (out - expected).abs().max() <= 1e-4
    assert max(sizes) == 40000 and 10000 in sizes


def test_oom_below_minimum_chunk_is_raised(ctx, monkeypatch):
    def always(self, inputs, z):
        raise torch.OutOfMemoryError("simulated")

    monkeypatch.setattr(CPPNNet, "forward", always)
    with pytest.raises(torch.OutOfMemoryError):
        render_layer(_layer(), CANVAS, canvas_region(CANVAS), ctx)


def test_cancel_raises(ctx):
    ctx.chunk_px = 4096
    with pytest.raises(RenderCancelled):
        render_layer(_layer(), CANVAS, canvas_region(CANVAS), ctx, should_cancel=lambda: True)


def test_image_layer_renders_the_image(ctx, tmp_path):
    layer = new_image_layer("img", _red_blue(ctx, tmp_path))
    out = render_layer(layer, SQUARE, canvas_region(SQUARE), ctx)
    assert out[50, 25].tolist() == pytest.approx([1, 0, 0, 1], abs=0.01)
    assert out[50, 75].tolist() == pytest.approx([0, 0, 1, 1], abs=0.01)
    assert out[0, 0].tolist() == pytest.approx([1, 0, 0, 1], abs=0.01)


def test_image_layer_scaled_down_leaves_transparent_surround(ctx, tmp_path):
    layer = new_image_layer("img", _red_blue(ctx, tmp_path))
    layer.transform.scale = 0.5
    out = render_layer(layer, SQUARE, canvas_region(SQUARE), ctx)
    assert out[5, 5].tolist() == [0, 0, 0, 0]
    assert out[50, 40].tolist() == pytest.approx([1, 0, 0, 1], abs=0.01)


def test_no_mask_is_none(ctx):
    assert render_mask(_layer(), SQUARE, canvas_region(SQUARE), ctx) is None


def test_mask_alpha_channel_falls_back_to_luminance_and_inverts(ctx, tmp_path):
    layer = _layer()
    layer.mask = Mask(asset=_black_white(ctx, tmp_path), transform=Transform(), channel="alpha")
    region = canvas_region(SQUARE)
    m = render_mask(layer, SQUARE, region, ctx)
    assert m.shape == (100, 100)
    assert m[50, 25].item() == pytest.approx(0.0, abs=0.01) and m[50, 75].item() == pytest.approx(1.0, abs=0.01)
    layer.mask.invert = True
    m = render_mask(layer, SQUARE, region, ctx)
    assert m[50, 25].item() == pytest.approx(1.0, abs=0.01) and m[50, 75].item() == pytest.approx(0.0, abs=0.01)


def test_mask_uses_real_alpha_when_present(ctx, tmp_path):
    arr = np.full((64, 64, 4), 255, np.uint8)
    arr[:, :32, 3] = 0
    layer = _layer()
    layer.mask = Mask(asset=ctx.assets.add_file(_png(tmp_path / "a.png", arr)), transform=Transform())
    m = render_mask(layer, SQUARE, canvas_region(SQUARE), ctx)
    assert m[50, 25].item() == pytest.approx(0.0, abs=0.01) and m[50, 75].item() == pytest.approx(1.0, abs=0.01)


def test_luma_mask_is_grey_times_alpha(ctx, tmp_path):
    arr = np.full((64, 64, 4), 128, np.uint8)
    layer = _layer()
    layer.mask = Mask(asset=ctx.assets.add_file(_png(tmp_path / "g.png", arr)), transform=Transform(), channel="luma")
    m = render_mask(layer, SQUARE, canvas_region(SQUARE), ctx)
    assert m[50, 50].item() == pytest.approx((128 / 255) ** 2, abs=0.01)


def test_unlinked_mask_stays_put_and_linked_mask_follows_the_layer(ctx, tmp_path):
    layer = _layer()
    layer.mask = Mask(asset=_black_white(ctx, tmp_path), transform=Transform())
    region = canvas_region(SQUARE)
    still = render_mask(layer, SQUARE, region, ctx)
    layer.transform.tx = 0.5
    assert torch.equal(render_mask(layer, SQUARE, region, ctx), still)
    layer.mask.linked = True
    moved = render_mask(layer, SQUARE, region, ctx)
    assert moved[50, 60].item() == pytest.approx(0.0, abs=0.01)   # the black half has shifted right
    assert moved[50, 90].item() == pytest.approx(1.0, abs=0.01)
    assert moved[50, 10].item() == pytest.approx(0.0, abs=0.01)   # outside the mask image


def test_image_input_changes_the_output_only_inside_the_image(ctx, tmp_path):
    g = np.random.default_rng(0).integers(0, 255, (32, 64, 3), dtype=np.uint8)
    asset = ctx.assets.add_file(_png(tmp_path / "noise.png", g))
    region = canvas_region(SQUARE)
    on = render_layer(_layer(image_inputs=[ImageInputSpec(asset=asset, gain=1.0)]), SQUARE, region, ctx)
    off = render_layer(_layer(image_inputs=[ImageInputSpec(asset=asset, gain=0.0)]), SQUARE, region, ctx)
    assert (on[:24] - off[:24]).abs().max() <= 1e-6 and (on[76:] - off[76:]).abs().max() <= 1e-6
    assert (on[30:70] - off[30:70]).abs().max() > 1e-3


def test_random_document_validates_and_names_layers():
    doc = random_document(300, 200, 3, seed=1)
    validate(doc)
    assert [layer.name for layer in doc.layers] == ["Layer 0", "Layer 1", "Layer 2"]
    assert [layer.net.seed for layer in doc.layers] == [1, 2, 3]
    assert (doc.layers[0].blend, doc.layers[0].opacity) == ("normal", 1.0)
    assert (doc.layers[2].blend, doc.layers[2].opacity) == ("screen", 0.6)
    assert doc.layers[0].net.widths == [512, 128, 64, 32, 16, 16, 3]
    assert random_document(30, 20, 1, seed=1, preset="tiny").layers[0].net.widths == [512, 64, 3]


# ---- the mip level must not depend on the tile ----


@pytest.mark.parametrize("scale, rotation", [(0.5, 0.0), (0.25, 0.0), (0.5, 0.6), (1.0, 0.3)])
def test_minified_image_layers_render_the_same_tiled_and_untiled(ctx, tmp_path, scale, rotation):
    noise = np.random.default_rng(1).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    layer = new_image_layer("img", ctx.assets.add_file(_png(tmp_path / "noise.png", noise)))
    layer.transform.scale, layer.transform.rotation = scale, rotation
    layer.transform.tx, layer.transform.ty = 0.137, -0.071
    region = canvas_region(CANVAS)  # 300 x 200: the image is minified 2x at scale 1, 4x at 0.5, 8x at 0.25
    full = render_layer(layer, CANVAS, region, ctx)
    out = torch.zeros_like(full)
    for px0, py0, sub in iter_tiles(region, 64):
        out[py0 : py0 + sub.height, px0 : px0 + sub.width] = render_layer(layer, CANVAS, sub, ctx)
    assert (out - full).abs().max() <= 1e-3


@pytest.mark.parametrize("border", [0, 255])
def test_past_its_picture_a_painted_mask_goes_on_as_at_its_edge(ctx, border):
    """A masked layer moved or turned shows no strip where the mask's picture ends."""
    grey = np.full((64, 64), border, np.uint8)
    grey[20:44, 20:44] = 255 - border
    layer = _layer()
    layer.mask = Mask(asset=ctx.assets.add_array(grey), channel="luma", linked=True, fill=1.0)
    region = canvas_region(SQUARE)
    still = render_mask(layer, SQUARE, region, ctx)
    layer.transform = Transform(tx=0.4, ty=0.3, rotation=0.5)
    edges = render_mask(layer, SQUARE, region, ctx)
    for side in (edges[0], edges[-1], edges[:, 0], edges[:, -1]):
        assert torch.allclose(side, torch.full_like(side, border / 255), atol=1e-4)
    layer.mask.invert = True
    assert torch.allclose(render_mask(layer, SQUARE, region, ctx), 1 - edges, atol=1e-4)
    # one that lies where it did is what it was, whatever the rule past its edge
    layer.transform, layer.mask.invert, layer.mask.fill = Transform(), False, 0.0
    assert torch.equal(render_mask(layer, SQUARE, region, ctx), still)
