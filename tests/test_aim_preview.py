"""The picture an objective trains toward, as the Train tab shows it: target and fade together."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cppn_studio.app.server import create_app
from cppn_studio.app.session import CommandError, Session


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _left_half():
    """Opaque orange on the left half, fully transparent on the right."""
    arr = np.zeros((40, 60, 4), np.uint8)
    arr[..., :3] = (200, 60, 30)
    arr[:, :30, 3] = 255
    return _png(arr)


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [8], "output": "rgba"}})
    asset = s.import_asset(_left_half(), "half.png")["id"]
    objective = {"id": "img", "kind": "image", "asset": asset, "fit": "stretch", "channels": "a", "outside": "fade", "feather": 0.2, "edge": 0.0}
    s.apply({"op": "set_train", "id": layer, "props": {"objectives": [objective]}})
    return s


def _set(session, **props):
    layer = session.doc.layers[0]
    o = layer.train.objectives[0]
    session.apply({"op": "set_train", "id": layer.id, "props": {"objectives": [{"id": o.id, "kind": o.kind, "asset": o.asset, "fit": o.fit, "channels": o.channels, "outside": o.outside, "feather": o.feather, "edge": o.edge, **props}]}})


def test_the_aim_is_the_target_with_the_transparency_training_asks_for(session):
    aim = session.objective_aim(session.doc.layers[0].id, "img", 120)
    assert aim.shape == (80, 120, 4) and aim.dtype == np.uint8  # the canvas's shape, long side as asked
    row = aim[40, :, 3].astype(int)
    assert row[:58].min() == 255  # solid on the target
    assert 0 < row[66] < 255  # fading just past its outline: a fifth of the height is 16 px here
    assert row[80:].max() == 0  # gone further out
    assert np.all(np.diff(row[60:80]) <= 0)  # and only ever fading
    assert tuple(aim[40, 10, :3]) == (200, 60, 30)  # the target's colours come along
    assert tuple(aim[40, 66, :3]) == (128, 128, 128)  # past the outline the colours are the layer's own: grey


def test_the_aim_follows_feather_and_edge(session):
    layer = session.doc.layers[0].id
    wide = session.objective_aim(layer, "img", 120)[40, :, 3].astype(int)
    _set(session, feather=0.05)
    narrow = session.objective_aim(layer, "img", 120)[40, :, 3].astype(int)
    assert (narrow > 0).sum() < (wide > 0).sum()
    _set(session, feather=0.05, edge=-0.1)
    inward = session.objective_aim(layer, "img", 120)[40, :, 3].astype(int)
    assert inward[55] < 255  # starts fading inside the target
    _set(session, outside="clear")
    clear = session.objective_aim(layer, "img", 120)[40, :, 3].astype(int)
    assert clear[:58].min() == 255 and clear[62:].max() == 0  # no fade: the target's own outline


def test_an_unknown_objective_is_an_error(session):
    with pytest.raises(CommandError):
        session.objective_aim(session.doc.layers[0].id, "nope", 120)


def test_the_aim_is_served_as_a_png(session):
    app = create_app(session, None, mads_per_sec=1e15)
    try:
        client = TestClient(app, base_url="http://127.0.0.1", headers={"host": "127.0.0.1"})
        layer = session.doc.layers[0].id
        r = client.get(f"/api/layers/{layer}/aim/img?size=90")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        img = Image.open(io.BytesIO(r.content))
        assert img.mode == "RGBA" and img.size == (90, 60)
        assert client.get(f"/api/layers/{layer}/aim/nope").status_code == 404
    finally:
        app.state.worker.stop()


def test_the_aim_can_be_asked_for_another_outside_without_changing_the_document(session):
    """The Outside tiles show each choice on the real target, so the aim takes an override."""
    layer = session.doc.layers[0].id
    before = session.doc.layers[0].train.objectives[0]
    clear = session.objective_aim(layer, "img", 120, outside="clear")[40, :, 3].astype(int)
    assert clear[:58].min() == 255 and clear[62:].max() == 0  # the target's own outline, no fade
    assert session.doc.layers[0].train.objectives[0] == before
    with pytest.raises(CommandError):
        session.objective_aim(layer, "img", 120, outside="sideways")


def test_the_aim_route_takes_the_override(session):
    app = create_app(session, None, mads_per_sec=1e15)
    try:
        client = TestClient(app, base_url="http://127.0.0.1", headers={"host": "127.0.0.1"})
        layer = session.doc.layers[0].id
        r = client.get(f"/api/layers/{layer}/aim/img?size=120&outside=clear")
        assert r.status_code == 200
        alpha = np.asarray(Image.open(io.BytesIO(r.content)))[40, :, 3].astype(int)
        assert alpha[62:].max() == 0
    finally:
        app.state.worker.stop()


@pytest.mark.parametrize("kind", ["spectral", "style"])
def test_a_detail_or_style_goal_on_another_layer_shows_that_layer(session, kind):
    """The Train tab shows the target picture for any goal aimed at other layers, not only Colour."""
    layer = session.doc.layers[0].id
    other = session.apply({"op": "add_cppn", "seed": 21, "preset": "tiny"})
    session.apply({"op": "set_train", "id": layer, "props": {"objectives": [{"id": "g", "kind": kind, "source": "layer", "layer": other}]}})
    aim = session.objective_aim(layer, "g", 120, outside="clear")
    assert aim.shape == (80, 120, 4)
    assert aim[..., 3].min() == 255  # a reference picture: nothing asked of the transparency
    assert aim[..., :3].std() > 0  # the other layer's picture, not a flat grey
