"""The small chart each goal shows in its settings: how the layer compares with what it aims at."""

import io
import math

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from cppn_studio.app.server import create_app
from cppn_studio.app.session import CommandError, Session
from cppn_studio.train import losses as L


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _halves():
    """Black on the left half, white on the right, opaque."""
    arr = np.zeros((40, 60, 3), np.uint8)
    arr[:, 30:] = 255
    return _png(arr)


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [8], "output": "rgba"}})
    s.halves = s.import_asset(_halves(), "halves.png")["id"]
    return s


def _goal(session, **o):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"objectives": [{"id": "g", **o}]}})
    return session.objective_chart(layer, "g")


def test_a_colour_goal_charts_each_colour_and_opacity(session):
    chart = _goal(session, kind="image", asset=session.halves, fit="stretch")
    assert chart["type"] == "channels"
    assert [s["of"] for s in chart["series"]] == ["red", "green", "blue", "opacity"]
    for s in chart["series"]:
        target, made = s["target"], s["layer"]
        assert len(target) == len(made) == 32
        assert math.isclose(sum(target), 1, abs_tol=1e-3) and math.isclose(sum(made), 1, abs_tol=1e-3)
    red = chart["series"][0]["target"]
    assert red[0] > 0.45 and red[-1] > 0.45  # half black, half white


def test_a_colour_goal_without_transparency_charts_red_green_and_blue(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_net", "id": layer, "props": {"alpha": False}})
    chart = _goal(session, kind="image", asset=session.halves, fit="stretch")
    assert [s["of"] for s in chart["series"]] == ["red", "green", "blue"]
    chart = _goal(session, kind="image", asset=session.halves, fit="stretch", channels="rg")
    assert [s["of"] for s in chart["series"]] == ["red", "green"]


def test_a_brightness_goal_charts_brightness(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_net", "id": layer, "props": {"alpha": False}})
    chart = _goal(session, kind="image", asset=session.halves, fit="stretch", metric="luma")
    assert chart["type"] == "histogram" and chart["of"] == "brightness"
    assert chart["target"][0] > 0.45 and chart["target"][-1] > 0.45
    session.apply({"op": "set_net", "id": layer, "props": {"alpha": True}})
    chart = _goal(session, kind="image", asset=session.halves, fit="stretch", metric="luma")
    assert [s["of"] for s in chart["series"]] == ["brightness", "opacity"]


def test_a_structure_goal_charts_edge_strength(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_net", "id": layer, "props": {"alpha": False}})
    chart = _goal(session, kind="image", asset=session.halves, fit="stretch", metric="ssim")
    assert chart["type"] == "histogram" and chart["of"] == "edges"
    target = chart["target"]
    assert len(target) == len(chart["layer"]) == 32 and math.isclose(sum(target), 1, abs_tol=1e-3)
    assert target[0] > 0.9  # flat but for the one edge down the middle
    assert sum(target[16:]) > 0.005  # and that edge is sharp
    session.apply({"op": "set_net", "id": layer, "props": {"alpha": True}})
    chart = _goal(session, kind="image", asset=session.halves, fit="stretch", metric="ssim")
    assert chart["type"] == "histogram" and chart["of"] == "edges"  # the edges alone, transparency or not


def test_a_picture_goal_on_one_colour_charts_that_colour(session):
    assert _goal(session, kind="image", asset=session.halves, fit="stretch", channels="r")["of"] == "red"
    assert _goal(session, kind="image", asset=session.halves, fit="stretch", channels="a")["of"] == "opacity"


def test_a_vignette_charts_what_is_asked_from_the_middle_out(session):
    chart = _goal(session, kind="image", source="vignette", size=0.8, softness=0.5)
    assert chart["type"] == "profile" and chart["of"] == "opacity"
    target = chart["target"]
    assert len(target) == len(chart["layer"]) and len(target) >= 16
    assert target[0] > 0.95 and target[-1] < 0.05  # solid in the middle, gone at the corners
    assert all(b <= a + 1e-6 for a, b in zip(target, target[1:]))  # only ever fading
    assert math.isclose(chart["edge"], 1 / math.sqrt(2), abs_tol=1e-6)  # the middle of an edge, as a share of the way to a corner


def test_a_vignette_on_a_layer_without_transparency_charts_brightness(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_net", "id": layer, "props": {"alpha": False}})
    assert _goal(session, kind="image", source="vignette", channels="rgb")["of"] == "brightness"


def test_a_spectral_goal_charts_both_spectra_and_its_band(session):
    chart = _goal(session, kind="spectral", asset=session.halves, fit="stretch", band_low=0.2, band_high=0.7)
    assert chart["type"] == "spectrum" and chart["band"] == [0.2, 0.7]
    assert len(chart["target"]) == len(chart["layer"]) >= 16


def test_a_slope_spectrum_charts_the_slope(session):
    chart = _goal(session, kind="spectral", spectrum="slope", beta=2.0)
    want = L.slope_spectrum(2.0, bins=len(chart["target"]) + 1)
    assert np.allclose(chart["target"], want.numpy(), atol=1e-4)


def test_a_style_goal_charts_both_palettes(session, monkeypatch):
    monkeypatch.setattr(L, "vgg_weights_present", lambda: False)  # no feature network on hand: palettes only
    chart = _goal(session, kind="style", asset=session.halves, fit="stretch")
    assert chart["type"] == "style" and chart["gaps"] is None
    assert len(chart["target"]) == len(chart["layer"]) == 6
    assert chart["target"][0] == "#000000" and chart["target"][-1] == "#ffffff"  # darkest to lightest


def test_style_gaps_are_shares_from_same_to_far(session):
    from cppn_studio.train.trainer import style_gaps

    g = torch.eye(4)
    assert style_gaps([g, g], [g, g * 3]) == [0.0, pytest.approx(4 / 13, abs=1e-4)]  # the loss, 16/36, as a share: 0 is the same texture, never 1


def test_a_weight_anchor_charts_how_far_each_layer_has_moved(session):
    layer = session.doc.layers[0]
    session.apply({"op": "set_train", "id": layer.id, "props": {"objectives": [{"id": "g", "kind": "anchor"}]}})
    with pytest.raises(CommandError):
        session.objective_chart(layer.id, "g")  # the anchor is taken when training starts
    session.ctx.nets.ensure_anchor(layer)
    chart = session.objective_chart(layer.id, "g")
    assert chart["type"] == "layers" and len(chart["values"]) >= 2 and max(chart["values"]) == 0
    net = session.ctx.nets.get(layer)
    with torch.no_grad():
        first = next(net.parameters())
        first.add_(first.abs().mean())
    moved = session.objective_chart(layer.id, "g")["values"]
    assert moved[0] > 0 and moved[-1] == 0 and all(0 <= v < 1 for v in moved)


def test_a_goal_that_is_not_there_is_refused(session):
    with pytest.raises(CommandError):
        session.objective_chart(session.doc.layers[0].id, "nope")


def test_the_chart_is_served(session):
    _goal(session, kind="image", asset=session.halves, fit="stretch")
    app = create_app(session, None, mads_per_sec=1e15)
    try:
        client = TestClient(app, base_url="http://127.0.0.1", headers={"host": "127.0.0.1"})
        layer = session.doc.layers[0].id
        got = client.get(f"/api/layers/{layer}/chart/g")
        assert got.status_code == 200 and got.json()["type"] == "channels"
        assert client.get(f"/api/layers/{layer}/chart/nope").status_code == 404
    finally:
        app.state.worker.stop()


def _square(ground):
    """An opaque grey square in the middle, see-through around it with `ground` as its hidden colour."""
    arr = np.zeros((40, 60, 4), np.uint8)
    arr[..., :3] = ground
    arr[10:30, 20:40] = (128, 128, 128, 255)
    return _png(arr)


def test_structure_charts_see_through_target_pixels_as_the_layer_not_their_hidden_colour(session):
    # the loss reads see-through target pixels as the layer's own picture: the chart must agree,
    # whatever colour the file keeps under them
    layer = session.doc.layers[0].id
    session.apply({"op": "set_net", "id": layer, "props": {"alpha": False}})
    dark, light = (session.import_asset(_square(g), f"square{g}.png")["id"] for g in (0, 255))
    charts = [_goal(session, kind="image", asset=a, fit="stretch", channels="rgb", metric="ssim") for a in (dark, light)]
    assert np.allclose(charts[0]["target"], charts[1]["target"], atol=1e-6)


def test_a_see_through_target_resized_keeps_no_trace_of_its_hidden_colour(session):
    # straight alpha resampled as it is would tint the square's soft edge with what lies under the clear part
    dark, light = (session.import_asset(_square(g), f"edge{g}.png")["id"] for g in (0, 255))
    a, b = (L.fit_target(session.ctx.assets, x, 97, 61, "stretch", "cpu") for x in (dark, light))
    assert torch.allclose(a[..., 3], b[..., 3])
    seen = a[..., 3] > 0.01
    assert seen.any() and torch.allclose(a[..., :3][seen], b[..., :3][seen], atol=1e-4)
