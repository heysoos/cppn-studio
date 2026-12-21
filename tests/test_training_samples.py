"""Where a training step looks, as the Train tab's Sampling picture shows it: the grid, the box
Area fits to the target, the points Scatter draws."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cppn_studio.app.server import create_app
from cppn_studio.app.session import CommandError, Session


def _left_third():
    """Opaque orange on the left third, fully transparent elsewhere."""
    arr = np.zeros((40, 60, 4), np.uint8)
    arr[..., :3] = (200, 60, 30)
    arr[:, :20, 3] = 255
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [8], "output": "rgba"}})
    asset = s.import_asset(_left_third(), "third.png")["id"]
    objective = {"id": "img", "kind": "image", "asset": asset, "fit": "stretch", "channels": "rgb", "outside": "clear"}
    s.apply({"op": "set_train", "id": layer, "props": {"objectives": [objective], "resolution": 64, "sampling": "grid"}})
    return s


def _train(session, **props):
    session.apply({"op": "set_train", "id": session.doc.layers[0].id, "props": props})


def test_grid_is_the_whole_canvas_one_dot_a_pixel(session):
    got = session.training_samples(session.doc.layers[0].id)
    assert got["sampling"] == "grid"
    assert got["grid"] == [64, 43] and got["count"] == 64 * 43
    assert got["box"] == [0.0, 0.0, 1.0, 1.0]
    assert got["points"] == []


def test_area_fits_its_grid_to_the_target(session):
    _train(session, sampling="area")
    got = session.training_samples(session.doc.layers[0].id)
    assert got["sampling"] == "area"
    x0, y0, x1, y1 = got["box"]
    assert x0 < 0.05 and 0.3 < x1 < 0.45  # the left third, a pixel or so to spare
    assert y0 < 0.05 and y1 > 0.95
    w, h = got["grid"]
    assert got["count"] == w * h and h > w  # a tall box: the grid follows its shape


def test_area_of_a_fading_target_is_the_whole_canvas(session):
    _train(session, sampling="area")
    o = session.doc.layers[0].train.objectives[0]
    session.apply({"op": "set_train", "id": session.doc.layers[0].id, "props": {"objectives": [{"id": o.id, "kind": "image", "asset": o.asset, "fit": "stretch", "channels": "rgba", "outside": "fade"}]}})
    assert session.training_samples(session.doc.layers[0].id)["box"] == [0.0, 0.0, 1.0, 1.0]


def test_scatter_draws_its_points_on_the_target(session):
    _train(session, sampling="scatter", points=300)
    got = session.training_samples(session.doc.layers[0].id)
    assert got["sampling"] == "scatter" and got["count"] == 300
    points = np.array(got["points"])
    assert points.shape == (300, 2)
    assert points[:, 0].max() < 0.4 and points.min() >= 0.0 and points[:, 1].max() <= 1.0


def test_scatter_shows_at_most_the_points_asked_for(session):
    _train(session, sampling="scatter", points=0)  # 0: as many as the grid has pixels
    got = session.training_samples(session.doc.layers[0].id, most=100)
    assert got["count"] == 64 * 43 and len(got["points"]) == 100


def test_scatter_with_nothing_to_scatter_trains_on_the_grid_fitted_to_the_target(session):
    o = session.doc.layers[0].train.objectives[0]
    session.apply({"op": "set_train", "id": session.doc.layers[0].id, "props": {"sampling": "scatter", "objectives": [{"id": o.id, "kind": "image", "asset": o.asset, "fit": "stretch", "channels": "rgb", "outside": "clear", "metric": "ssim"}]}})
    got = session.training_samples(session.doc.layers[0].id)
    assert got["sampling"] == "area" and got["points"] == []


def test_a_layer_that_does_not_train_has_no_samples(session):
    with pytest.raises(CommandError):
        session.training_samples("nope")


def test_the_samples_route(session):
    _train(session, sampling="scatter", points=50)
    app = create_app(session, None, mads_per_sec=1e15)
    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            got = client.get(f"/api/layers/{session.doc.layers[0].id}/samples").json()
            assert got["sampling"] == "scatter" and len(got["points"]) == 50
            assert client.get("/api/layers/nope/samples").status_code == 404
    finally:
        app.state.worker.stop()


def test_a_layer_not_set_up_to_train_shows_the_default_grid(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0]
    layer.train = None
    got = s.training_samples(layer.id)
    assert got["sampling"] == "grid" and got["box"] == [0.0, 0.0, 1.0, 1.0] and got["count"] > 0


def test_the_trainer_gives_a_steps_points_in_document_coordinates(session):
    from cppn_studio.train.trainer import Trainer

    layer = session.doc.layers[0]
    layer = session.doc.layers[0]
    got = Trainer(layer.id, session.ctx).samples(session.doc, layer, 200)
    assert got["sampling"] == "grid" and got["count"] == 64 * 43
    assert tuple(got["points"].shape) == (64 * 43, 2)  # the whole grid, a point a pixel
    assert float(got["points"][:, 0].abs().max()) < 1.5 and float(got["points"][:, 1].abs().max()) < 1.0

    _train(session, sampling="area")
    layer = session.doc.layers[0]
    got = Trainer(layer.id, session.ctx).samples(session.doc, layer, 200)
    r = got["region"]
    assert got["sampling"] == "area" and r.x1 < -0.3 and tuple(got["points"].shape) == (r.width * r.height, 2)

    _train(session, sampling="scatter", points=500)
    layer = session.doc.layers[0]
    got = Trainer(layer.id, session.ctx).samples(session.doc, layer, 200)
    assert got["sampling"] == "scatter" and got["count"] == 500
    assert tuple(got["points"].shape) == (200, 2) and float(got["points"][:, 0].max()) < -0.3  # on the left third


def test_scatter_beside_a_goal_that_cannot_be_scattered_shows_both(session):
    # the points are for the goals that scatter; a Structure goal trains on the grid fitted to its
    # target, and the picture must show that box too, and say which goal is which
    layer = session.doc.layers[0].id
    o = session.doc.layers[0].train.objectives[0]
    keep = {"id": "keep", "kind": "image", "source": "original", "channels": "rgb"}
    structure = {"id": "edges", "kind": "image", "asset": o.asset, "fit": "stretch", "channels": "rgb", "outside": "clear", "metric": "ssim"}
    session.apply({"op": "set_train", "id": layer, "props": {"sampling": "scatter", "points": 200, "objectives": [keep, structure]}})
    session.train_start(layer)
    session.train_run(60.0, until_step=2)
    assert session.trainer.spots is not None  # while it trains: the points its last step drew
    for got in (session.training_samples(layer), (session.train_stop(), session.training_samples(layer))[1]):
        assert got["sampling"] == "scatter" and len(got["points"]) == 200
        assert got["scattered"] == ["keep"] and got["fitted"] == ["edges"]
        x0, y0, x1, y1 = got["fitted_box"]
        assert x0 < 0.05 and 0.3 < x1 < 0.45 and y0 < 0.05 and y1 > 0.95  # the left third


def test_scatter_alone_has_no_fitted_box(session):
    _train(session, sampling="scatter", points=50)
    got = session.training_samples(session.doc.layers[0].id)
    assert got["fitted"] == [] and got["fitted_box"] is None
