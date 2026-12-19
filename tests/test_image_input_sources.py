"""Image inputs read an imported image or a layer, as grey, RGB or RGBA (plan item 13)."""

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session
from cppn_studio.document.model import ImageInputSpec
from cppn_studio.document.serialize import doc_from_json, doc_to_json, referenced_assets
from cppn_studio.net.coords import canvas_region, region_grid
from cppn_studio.net.cppn import n_inputs
from cppn_studio.render.layer import build_inputs


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 40, "height_px": 30}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _cppn(s):
    return s.doc.layers[0]


def _paint(s, colour):
    layer = s.apply({"op": "add_paint"})
    s.apply({"op": "fill", "id": layer, "on": "layer", "colour": colour})
    return layer


def _red_asset(s, tmp_path):
    arr = np.zeros((30, 40, 3), np.uint8)
    arr[..., 0] = 255
    path = tmp_path / "red.png"
    Image.fromarray(arr).save(path)
    return s.ctx.assets.add_file(path)


def _set_inputs(s, inputs):
    s.apply({"op": "set_net", "id": _cppn(s).id, "props": {"image_inputs": inputs}})


def _columns(s):
    """The network's inputs at the canvas centre, one per column."""
    canvas = s.doc.canvas
    region = canvas_region(canvas, 40, 30)
    xy = region_grid(region, s.ctx.device)[15:16, 20:21].reshape(-1, 2)
    return build_inputs(_cppn(s).net, xy, s.ctx, canvas.width_px / canvas.height_px, 2 / 30)[0]


def test_an_old_image_input_loads_as_grey_from_its_image():
    spec = ImageInputSpec(asset="abc", gain=0.5)
    assert spec.channels == "grey" and spec.layer == ""


@pytest.mark.parametrize("channels, width", [("grey", 1), ("rgb", 3), ("rgba", 4)])
def test_each_channel_mode_adds_its_number_of_inputs(session, tmp_path, channels, width):
    asset = _red_asset(session, tmp_path)
    _set_inputs(session, [{"asset": asset, "channels": channels}])
    assert n_inputs(_cppn(session).net) == len(_cppn(session).net.inputs) + width
    assert _columns(session).shape[0] == n_inputs(_cppn(session).net)


def test_rgb_reads_the_image_channel_by_channel(session, tmp_path):
    asset = _red_asset(session, tmp_path)
    _set_inputs(session, [{"asset": asset, "channels": "rgb"}])
    r, g, b = _columns(session)[-3:].tolist()
    assert r > g + 0.5 and g == pytest.approx(b)


def test_an_input_made_from_a_layer_reads_its_picture(session):
    red = _paint(session, "#ff0000")
    _set_inputs(session, [{"asset": "", "layer": red, "channels": "rgba", "gain": 2.0}])
    r, g, b, a = _columns(session)[-4:].tolist()
    assert r == pytest.approx(1.0, abs=1e-3)  # gain * (1 - 0.5)
    assert g == pytest.approx(-1.0, abs=1e-3) and b == pytest.approx(-1.0, abs=1e-3)
    assert a == pytest.approx(1.0, abs=1e-3)


def test_a_layer_source_reads_the_layer_as_it_looks(session):
    red = _paint(session, "#ff0000")
    session.apply({"op": "set_layer", "id": red, "props": {"adjust": {"invert": True}}})
    _set_inputs(session, [{"asset": "", "layer": red, "channels": "rgb"}])
    r, g, _ = _columns(session)[-3:].tolist()
    assert r < 0 < g  # inverted red is cyan


def test_an_input_from_a_layer_that_is_gone_reads_nothing(session):
    red = _paint(session, "#ff0000")
    _set_inputs(session, [{"asset": "", "layer": red, "channels": "rgb"}])
    session.apply({"op": "remove_layer", "id": red})
    assert _columns(session)[-3:].tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_the_reading_layer_redraws_when_its_source_changes(session):
    red = _paint(session, "#ff0000")
    _set_inputs(session, [{"asset": "", "layer": red, "channels": "grey"}])
    before = session.state_key(_cppn(session))
    session.apply({"op": "fill", "id": red, "on": "layer", "colour": "#00ff00"})
    assert session.state_key(_cppn(session)) != before
    assert _columns(session)[-1].item() == pytest.approx(1 / 3 - 0.5, abs=1e-3)  # the picture is not stale


@pytest.mark.parametrize(
    "bad",
    [
        {"asset": "x", "channels": "cmyk"},
        {"asset": ""},
    ],
)
def test_bad_image_inputs_are_refused(session, bad):
    with pytest.raises(CommandError):
        _set_inputs(session, [bad])


def test_a_network_cannot_read_its_own_picture(session):
    with pytest.raises(CommandError):
        _set_inputs(session, [{"asset": "", "layer": _cppn(session).id}])


def test_inputs_and_masks_cannot_read_each_other_in_a_loop(session):
    red = _paint(session, "#ff0000")
    _set_inputs(session, [{"asset": "", "layer": red}])
    with pytest.raises(CommandError, match="loop"):
        session.apply({"op": "set_mask", "id": red, "mask": {"layer": _cppn(session).id, "channel": "luma"}})


def test_layer_sources_save_and_reference_no_image(session):
    red = _paint(session, "#ff0000")
    _set_inputs(session, [{"asset": "", "layer": red, "channels": "rgba", "gain": 0.5}])
    doc = doc_from_json(doc_to_json(session.doc))
    assert doc.layers[0].net.image_inputs == [ImageInputSpec(asset="", gain=0.5, layer=red, channels="rgba")]
    assert "" not in referenced_assets(doc)


# --- the source layer's effects ---


def _edge(s):
    layer = s.apply({"op": "add_paint"})
    stops = [[0, "#000000"], [0.5, "#000000"], [0.5001, "#ffffff"], [1, "#ffffff"]]
    s.apply({"op": "fill", "id": layer, "on": "layer", "gradient": {"kind": "linear", "from": [-4 / 3, 0], "to": [4 / 3, 0], "stops": stops}})
    return layer


def test_an_input_made_from_a_layer_reads_its_effects(session):
    edge = _edge(session)
    _set_inputs(session, [{"asset": "", "layer": edge, "channels": "grey"}])
    plain = _columns(session)[-1].item()  # at the centre: right at the edge
    fx = session.apply({"op": "add_effect", "id": edge, "kind": "blur", "params": {"radius": 0.4}})
    blurred = _columns(session)[-1].item()
    assert plain != pytest.approx(blurred, abs=0.05)
    session.apply({"op": "set_effect", "id": edge, "effect": fx, "props": {"enabled": False}})
    assert _columns(session)[-1].item() == pytest.approx(plain, abs=1e-6)


def test_the_picture_key_changes_with_the_sources_effects(session):
    edge = _edge(session)
    src = lambda: next(l for l in session.doc.layers if l.id == edge)
    plain = session.picture_key(src())
    fx = session.apply({"op": "add_effect", "id": edge, "kind": "blur", "params": {"radius": 0.05}})
    a = session.picture_key(src())
    session.apply({"op": "set_effect", "id": edge, "effect": fx, "props": {"params": {"radius": 0.1}}})
    b = session.picture_key(src())
    session.apply({"op": "set_layer", "id": edge, "props": {"effects_on": False}})
    c = session.picture_key(src())
    assert len({plain, a, b}) == 3 and c == plain
