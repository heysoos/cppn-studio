"""Colour model (rgb / hsv / oklab / evenlab / gradient) and alpha are two independent settings."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.document.model import Canvas
from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, validate
from cppn_studio.factory import new_cppn_layer, random_document
from cppn_studio.net.coords import canvas_region
from cppn_studio.net.cppn import out_channels
from cppn_studio.net.weights import output_labels
from cppn_studio.render import colour_space as cs
from cppn_studio.render.layer import _gradient_colours, _hsv_to_rgb, build_inputs, render_layer, to_rgba

CANVAS = Canvas(120, 80)
MODELS = ("rgb", "hsv", "oklab", "evenlab", "mono")
STOPS = [(0.0, "#102030"), (0.4, "#e0a030"), (1.0, "#30c0a0")]


def _layer(output="rgb", alpha=False, **kw):
    return new_cppn_layer("a", seed=5, widths=[16, 12], z_dim=3, output=output, alpha=alpha, **kw)


@pytest.mark.parametrize("alpha", [False, True])
@pytest.mark.parametrize("output", MODELS)
def test_every_model_with_or_without_alpha_renders_valid_straight_rgba(ctx, output, alpha):
    layer = _layer(output, alpha, gradient=STOPS)
    assert out_channels(layer.net) == (1 if output == "mono" else 3) + alpha
    assert len(output_labels(layer.net)) == out_channels(layer.net)
    out = render_layer(layer, CANVAS, canvas_region(CANVAS, 40, 30), ctx)
    assert out.shape == (30, 40, 4) and torch.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 1
    assert out[..., :3].std() > 0.01
    if not alpha:
        assert (out[..., 3] == 1).all()
    else:
        assert out[..., 3].std() > 0.01
    validate(random_document(10, 10, 1, 1))  # sanity: the default document is still valid


# the loop and colour-space options only apply to the gradient output
GRADIENT_OPTIONS = [(o, loop, sp) for o in MODELS for loop in (False, True) for sp in ("rgb", "oklab", "evenlab") if o == "mono" or (not loop and sp == "rgb")]


@pytest.mark.parametrize("alpha", [False, True])
@pytest.mark.parametrize("output,loop,space", GRADIENT_OPTIONS)
def test_gradients_flow_to_the_weights_without_nan(ctx, output, alpha, loop, space):
    layer = _layer(output, alpha, gradient=STOPS, gradient_loop=loop, gradient_space=space)
    net = ctx.nets.get(layer)
    inputs = build_inputs(layer.net, torch.rand(200, 2, device=ctx.device) * 2 - 1, ctx, 1.5, 0.01)
    with torch.enable_grad():
        rgba = to_rgba(net(inputs, torch.tensor(layer.z, device=ctx.device)), layer.net)
        rgba.sum().backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert float(net.readout.weight.grad.abs().sum()) > 0


# ---- migration ----


def test_an_rgba_file_loads_as_rgb_with_alpha_and_renders_the_same(ctx):
    layer = _layer("rgb", True)
    expected = render_layer(layer, CANVAS, canvas_region(CANVAS, 40, 30), ctx)
    data = json.loads(doc_to_json(__import__("cppn_studio.document.model", fromlist=["Document"]).Document(CANVAS, [layer])))
    net = data["layers"][0]["net"]
    for key in ("alpha", "gradient_loop", "gradient_space"):
        net.pop(key)
    net["output"] = "rgba"
    data["schema"] = 4
    loaded = doc_from_json(json.dumps(data))
    spec = loaded.layers[0].net
    assert spec.output == "rgb" and spec.alpha is True
    after = render_layer(loaded.layers[0], CANVAS, canvas_region(CANVAS, 40, 30), ctx)
    assert torch.equal(after, expected)
    raw = ctx.nets.get(loaded.layers[0])
    assert raw.readout.out_features == 4


def test_a_set_net_rgba_command_still_works_as_rgb_plus_alpha(tmp_path, device):
    s = Session(device, tmp_path / "w", tmp_path / "h", seed=1)
    lid = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": lid, "props": {"output": "rgba"}})
    net = s.doc.layers[0].net
    assert net.output == "rgb" and net.alpha is True
    s.undo()
    assert s.doc.layers[0].net.alpha is False


def test_set_net_takes_alpha_and_the_new_options_one_undo_step_each(tmp_path, device):
    s = Session(device, tmp_path / "w", tmp_path / "h", seed=1)
    lid = s.doc.layers[0].id
    for props in ({"output": "oklab"}, {"alpha": True}, {"output": "mono", "gradient_loop": True}, {"gradient_space": "oklab"}):
        s.apply({"op": "set_net", "id": lid, "props": props})
    net = s.doc.layers[0].net
    assert (net.output, net.alpha, net.gradient_loop, net.gradient_space) == ("mono", True, True, "oklab")
    for _ in range(4):
        assert s.undo()
    net = s.doc.layers[0].net
    assert (net.output, net.alpha, net.gradient_loop, net.gradient_space) == ("rgb", False, False, "rgb")


def test_bad_values_are_refused(tmp_path, device):
    s = Session(device, tmp_path / "w", tmp_path / "h", seed=1)
    lid = s.doc.layers[0].id
    for props in ({"output": "cmyk"}, {"gradient_space": "hsl"}, {"alpha": "yes"}, {"gradient_loop": 3}):
        with pytest.raises((CommandError, DocumentError)):
            s.apply({"op": "set_net", "id": lid, "props": props})
    assert s.doc.layers[0].net.output == "rgb"


def test_the_options_survive_json(ctx):
    from cppn_studio.document.model import Document

    layer = _layer("mono", True, gradient=STOPS, gradient_loop=True, gradient_space="oklab")
    doc = doc_from_json(doc_to_json(Document(CANVAS, [layer])))
    assert doc.layers[0].net == layer.net


# ---- hue ----


def test_hue_is_periodic_and_continuous_round_the_wheel():
    h = torch.linspace(-1.3, 2.3, 500)
    sv = torch.full_like(h, 0.8)
    rgb = _hsv_to_rgb(torch.stack([h, sv, sv], dim=1))
    assert (rgb - _hsv_to_rgb(torch.stack([h + 1.0, sv, sv], dim=1))).abs().max() < 1e-5
    assert (rgb[1:] - rgb[:-1]).abs().max() < 0.06  # no jump anywhere, the wrap at 0/1 included


def test_hue_reaches_the_net_unbounded(ctx):
    layer = _layer("hsv")
    net = ctx.nets.get(layer)
    inputs = build_inputs(layer.net, torch.rand(400, 2, device=ctx.device) * 2 - 1, ctx, 1.5, 0.01)
    raw = net(inputs, torch.tensor(layer.z, device=ctx.device)).detach()
    assert float(raw[:, 0].max() - raw[:, 0].min()) > 0.5  # not squashed through a sigmoid into (0, 1) per se: any real value
    assert ((raw[:, 1:] > 0) & (raw[:, 1:] < 1)).all()


def test_a_fresh_hsv_network_spreads_hue_over_about_a_turn(ctx):
    spreads = []
    for seed in range(6):
        layer = new_cppn_layer("a", seed=seed, widths=[32, 24], output="hsv")
        net = ctx.nets.get(layer)
        inputs = build_inputs(layer.net, (torch.rand(2000, 2, device=ctx.device) * 2 - 1), ctx, 1.5, 0.01)
        h = net(inputs, torch.tensor(layer.z, device=ctx.device)).detach()[:, 0] * cs.HUE_SCALE
        spreads.append(float(h.max() - h.min()))
    assert 0.4 < float(np.median(spreads)) < 4.0


# ---- OKLab ----


def test_oklab_round_trip():
    rgb = torch.rand(500, 3)
    back = cs.oklab_to_linear(cs.linear_to_oklab(cs.srgb_to_linear(rgb)))
    assert (cs.linear_to_srgb(back) - rgb).abs().max() < 1e-4


def test_oklab_white_and_black():
    white = cs.linear_to_oklab(torch.ones(1, 3))
    assert float(white[0, 0]) == pytest.approx(1.0, abs=1e-3) and white[0, 1:].abs().max() < 1e-3
    assert cs.linear_to_oklab(torch.zeros(1, 3)).abs().max() < 1e-6


def _hue(lab):
    return torch.atan2(lab[..., 2], lab[..., 1])


def test_the_gamut_clip_keeps_hue_and_lightness_for_an_out_of_gamut_colour():
    lab = torch.tensor([[0.7, 0.30, 0.20], [0.4, -0.25, 0.25], [0.9, 0.2, -0.3], [0.2, 0.0, -0.3]])
    lin = cs.oklab_to_linear(lab)
    assert ((lin < 0) | (lin > 1)).any()  # these really are outside
    clipped = cs.gamut_clip(lab)
    assert clipped.min() >= -1e-6 and clipped.max() <= 1 + 1e-6
    back = cs.linear_to_oklab(clipped)
    diff = torch.remainder(_hue(back) - _hue(lab) + np.pi, 2 * np.pi) - np.pi
    assert diff.abs().max() < 0.01  # radians: per-channel clamping would swing it much further
    assert (back[:, 0] - lab[:, 0]).abs().max() < 0.01
    per_channel = cs.linear_to_oklab(lin.clamp(0, 1))
    shift = torch.remainder(_hue(per_channel) - _hue(lab) + np.pi, 2 * np.pi) - np.pi
    assert diff.abs().max() < shift.abs().max()


def test_in_gamut_colours_are_untouched_by_the_clip():
    lin = torch.rand(100, 3)
    lab = cs.linear_to_oklab(lin)
    assert (cs.gamut_clip(lab) - lin).abs().max() < 1e-5


def test_oklab_output_is_in_range_and_has_colour(ctx):
    layer = _layer("oklab")
    out = render_layer(layer, CANVAS, canvas_region(CANVAS, 40, 30), ctx)
    assert out.min() >= 0 and out.max() <= 1
    assert (out[..., :3].max(-1).values - out[..., :3].min(-1).values).mean() > 0.05  # not grey


# ---- Evenlab ----


def test_evenlab_agrees_with_its_authors_numbers():
    """#d92b4b is L .482, C .36 on meetevenlab.vercel.app, and L is CIE L* / 100."""
    rgb = torch.tensor([[0xD9, 0x2B, 0x4B], [0x80, 0x80, 0x80], [255, 255, 255], [0, 0, 0]]) / 255.0
    lab = cs.linear_to_evenlab(cs.srgb_to_linear(rgb))
    assert float(lab[0, 0]) == pytest.approx(0.482, abs=1e-3)
    assert float(lab[0, 1:].norm()) == pytest.approx(0.36, abs=2e-3)
    assert lab[1:, 0].tolist() == pytest.approx([0.5359, 1.0, 0.0], abs=1e-3)
    assert lab[1:, 1:].abs().max() < 1e-4


def test_evenlab_round_trip():
    rgb = torch.cat([torch.rand(500, 3), torch.rand(200, 3) * 0.03])  # the dark ones are on the straight part of the curve
    back = cs.evenlab_to_linear(cs.linear_to_evenlab(cs.srgb_to_linear(rgb)))
    assert (cs.linear_to_srgb(back) - rgb).abs().max() < 1e-4


def test_one_evenlab_lightness_is_one_luminance_in_every_hue_clipped_or_not():
    h = torch.linspace(0, 2 * np.pi, 100)
    for c in (0.1, 0.6):
        rgb = cs.gamut_clip(torch.stack([torch.full_like(h, 0.5), c * h.cos(), c * h.sin()], dim=1), cs.evenlab_to_linear)
        y = rgb @ torch.tensor([0.2126, 0.7152, 0.0722])
        assert rgb.min() >= 0 and rgb.max() <= 1 and (y.max() - y.min()) < 1e-3


def test_the_evenlab_output_can_make_every_screen_colour():
    corners = torch.cartesian_prod(*[torch.tensor([0.0, 1.0])] * 3)
    assert cs.linear_to_evenlab(corners)[:, 1:].abs().max() < cs.EVENLAB_AB_RANGE


def test_an_evenlab_gradient_hits_its_stops_and_mixes_its_own_way():
    stops = [(0.0, "#ff0000"), (1.0, "#0000ff")]
    t = torch.tensor([0.0, 0.5, 1.0])
    rgb, ok, even = (_gradient_colours(t, stops, False, space) for space in ("rgb", "oklab", "evenlab"))
    assert torch.allclose(even[[0, 2]], rgb[[0, 2]], atol=2e-3)
    assert min((even[1] - rgb[1]).abs().max(), (even[1] - ok[1]).abs().max()) > 0.03


@pytest.mark.parametrize("props", [{"output": "evenlab"}, {"output": "mono", "gradient_space": "evenlab"}])
def test_only_a_project_that_uses_evenlab_asks_for_its_schema(props):
    from cppn_studio.document.model import Document

    plain = Document(CANVAS, [_layer("oklab")])
    assert json.loads(doc_to_json(plain))["schema"] < 17
    doc = Document(CANVAS, [_layer(**{"output": "rgb", **props})])
    text = doc_to_json(doc)
    assert json.loads(text)["schema"] == 17 and doc_from_json(text).layers[0].net == doc.layers[0].net


# ---- gradient ----


def test_a_looped_gradient_is_continuous_across_the_wrap():
    t = torch.linspace(-0.01, 1.01, 2000)
    colours = _gradient_colours(t, STOPS, loop=True, space="rgb")
    assert (colours[1:] - colours[:-1]).abs().max() < 0.05
    assert (colours[0] - _gradient_colours(torch.tensor([0.99]), STOPS, True, "rgb")[0]).abs().max() < 0.2
    a = _gradient_colours(torch.tensor([0.0]), STOPS, True, "rgb")
    b = _gradient_colours(torch.tensor([1.0 - 1e-6]), STOPS, True, "rgb")
    assert (a - b).abs().max() < 1e-3


def test_a_looped_gradient_with_stops_at_both_ends_still_loops_smoothly():
    stops = [(0.0, "#000000"), (1.0, "#ffffff")]
    t = torch.linspace(0, 1.0 - 1e-6, 1000)
    colours = _gradient_colours(t, stops, loop=True, space="rgb")
    assert (colours[1:] - colours[:-1]).abs().max() < 0.05 and (colours[0] - colours[-1]).abs().max() < 0.05


def test_the_gradient_is_unchanged_without_the_new_options():
    t = torch.linspace(0, 1, 50)
    colours = _gradient_colours(t, STOPS, loop=False, space="rgb")
    assert torch.allclose(colours[0], torch.tensor([0x10, 0x20, 0x30]) / 255.0, atol=1e-6)
    assert torch.allclose(colours[-1], torch.tensor([0x30, 0xC0, 0xA0]) / 255.0, atol=1e-6)


def test_an_oklab_gradient_hits_its_stops_and_mixes_differently():
    stops = [(0.0, "#ff0000"), (1.0, "#0000ff")]
    t = torch.tensor([0.0, 0.5, 1.0])
    rgb = _gradient_colours(t, stops, False, "rgb")
    lab = _gradient_colours(t, stops, False, "oklab")
    assert torch.allclose(lab[[0, 2]], rgb[[0, 2]], atol=2e-3)
    assert (lab[1] - rgb[1]).abs().max() > 0.05 and lab.min() >= 0 and lab.max() <= 1


def test_a_looped_gradient_net_crosses_one_or_two_loops(ctx):
    crossed = []
    for seed in range(6):
        layer = new_cppn_layer("a", seed=seed, widths=[32, 24], output="mono", gradient_loop=True)
        net = ctx.nets.get(layer)
        inputs = build_inputs(layer.net, torch.rand(2000, 2, device=ctx.device) * 2 - 1, ctx, 1.5, 0.01)
        raw = net(inputs, torch.tensor(layer.z, device=ctx.device))[:, 0] * cs.LOOP_SCALE
        crossed.append(float(raw.max() - raw.min()))
    assert 0.4 < float(np.median(crossed)) < 4.0


# ---- training ----


def _target(alpha):
    y, x = np.mgrid[0:48, 0:48] / 48.0
    arr = np.stack([x, y, 1 - x, (x > 0.5).astype(float)], -1)
    return (arr * 255).astype(np.uint8)


@pytest.mark.parametrize("output", MODELS)
def test_each_model_with_alpha_trains_a_few_steps_toward_a_target_with_transparency(tmp_path, device, output):
    import io

    from PIL import Image

    s = Session(device, tmp_path / "w", tmp_path / "h", seed=4)
    lid = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": lid, "props": {"widths": [16, 12], "z_dim": 3, "output": output, "alpha": True, "gradient": STOPS}})
    buf = io.BytesIO()
    Image.fromarray(_target(True), "RGBA").save(buf, format="PNG")
    asset = s.import_asset(buf.getvalue(), "t.png")["id"]
    s.apply({"op": "set_train", "id": lid, "props": {"resolution": 64, "warmup": 0, "lr": 0.02, "objectives": [{"id": "img", "kind": "image", "asset": asset, "fit": "stretch"}]}})
    s.train_start(lid)
    s.train_run(30.0, until_step=8)
    assert s.trainer.status == "running", s.trainer.message
    losses = [h[1] for h in s.trainer.history]
    s.train_stop()
    assert all(np.isfinite(losses)) and len(losses) >= 3


def test_gradient_positions_must_be_numbers_from_0_to_1(tmp_path, device):
    s = Session(device, tmp_path / "w", tmp_path / "h", seed=1)
    lid = s.doc.layers[0].id
    for grad in ([[1.5, "#000000"], [1, "#ffffff"]], [[-1, "#000000"], [1, "#ffffff"]],
                 [["0", "#000000"], [1, "#ffffff"]], [[True, "#000000"], [1, "#ffffff"]]):
        with pytest.raises((CommandError, DocumentError)):
            s.apply({"op": "set_net", "id": lid, "props": {"gradient": grad}})


def test_gradient_stops_are_sorted_and_short_hex_is_accepted(tmp_path, device):
    s = Session(device, tmp_path / "w", tmp_path / "h", seed=1)
    lid = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": lid, "props": {"gradient": [[1, "#FFF"], [0, "#000"], [0.5, "#A0B0C0"]]}})
    assert s.doc.layers[0].net.gradient == [(0.0, "#000000"), (0.5, "#a0b0c0"), (1.0, "#ffffff")]


def test_palette_and_gradient_are_names_for_the_mono_output(tmp_path, device):
    s = Session(device, tmp_path / "w", tmp_path / "h", seed=1)
    lid = s.doc.layers[0].id
    for name in ("palette", "gradient"):
        s.apply({"op": "set_net", "id": lid, "props": {"output": "rgb"}})
        s.apply({"op": "set_net", "id": lid, "props": {"output": name}})
        assert s.doc.layers[0].net.output == "mono"


def test_a_bad_gradient_colour_error_names_the_accepted_forms(tmp_path, device):
    s = Session(device, tmp_path / "w", tmp_path / "h", seed=1)
    lid = s.doc.layers[0].id
    with pytest.raises((CommandError, DocumentError), match="#rgb"):
        s.apply({"op": "set_net", "id": lid, "props": {"gradient": [[0, "black"], [1, "#fff"]]}})


@pytest.mark.parametrize("output", ["oklab", "evenlab"])
def test_a_lightness_output_reads_like_an_rgb_grey(output):
    """A neutral OKLab or Evenlab output of v is the grey RGB shows for v: a fresh network, its outputs about
    0.5, is mid grey in both, not darker."""
    from cppn_studio.render.layer import to_rgba

    for v in (0.0, 0.25, 0.5, 0.8, 1.0):
        raw = torch.tensor([[v, 0.0, 0.0]])
        rgb = to_rgba(raw, _layer(output).net)[0, :3]
        assert torch.allclose(rgb, torch.full((3,), v), atol=2e-3), (v, rgb)


def test_palette_edits_are_labelled_palette_and_one_visit_is_one_step(tmp_path, device):
    s = Session(device, tmp_path / "w", tmp_path / "h", seed=1)
    lid = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": lid, "props": {"output": "mono"}})
    assert s.state()["undo"]["undoLabel"] == "Edit network"
    g = "palette-visit"
    s.apply({"op": "set_net", "id": lid, "props": {"gradient": [[0, "#000000"], [1, "#ff0000"]]}}, g)
    s.apply({"op": "set_net", "id": lid, "props": {"gradient_loop": True, "gradient_space": "oklab"}}, g)
    assert s.state()["undo"]["undoLabel"] == "Palette"
    s.apply({"op": "set_net", "id": lid, "props": {"gradient_space": "rgb"}})
    assert s.state()["undo"]["undoLabel"] == "Palette"
    s.apply({"op": "set_net", "id": lid, "props": {"gradient_loop": False, "widths": [8, 3]}})
    assert s.state()["undo"]["undoLabel"] == "Edit network"


def test_a_palette_put_back_as_it_was_leaves_no_undo_step(tmp_path, device):
    # The palette window's Cancel sends the original palette: nothing changes, so Ctrl+Z must not land on it
    s = Session(device, tmp_path / "w", tmp_path / "h", seed=1)
    lid = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": lid, "props": {"output": "mono"}})
    net = s.doc.layers[0].net
    s.apply({"op": "set_net", "id": lid, "props": {"gradient": net.gradient, "gradient_loop": net.gradient_loop}}, "g1")
    assert len(s._undo) == 1
    assert s.undo() and s.doc.layers[0].net.output == "rgb"
