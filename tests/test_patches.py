"""Patches: every step looks at the whole canvas once, and at a few close-up squares of it, each
compared with the same square of the target."""

import base64
import io
import math

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from cppn_studio.app.server import create_app
from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import Canvas
from cppn_studio.net.coords import canvas_region, pixel_size, region_grid
from cppn_studio.train import losses as L
from cppn_studio.train import sampling as S

CANVAS = Canvas(300, 200)


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _place_png(w=600, h=400):
    """Red says how far across the canvas a pixel is, green how far down: a patch of it gives away where it was cut."""
    y, x = np.mgrid[0:h, 0:w]
    return _png(np.stack([x * 255 // (w - 1), y * 255 // (h - 1), np.full_like(x, 128)], -1).astype(np.uint8))


def _busy_png(w=300, h=200):
    """Flat grey with one small noisy spot: a high emphasis sends every patch to the same place."""
    arr = np.full((h, w, 3), 128, np.uint8)
    arr[80:120, 130:170] = np.random.default_rng(0).integers(0, 255, (40, 40, 3), dtype=np.uint8)
    return _png(arr)


def _corner_png(w=150, h=100):
    y, x = np.mgrid[0:h, 0:w]
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = x * 255 // w, y * 255 // h, 128
    arr[h // 2 + 10 : h - 5, w // 2 + 10 : w - 10, 3] = 255
    return _png(arr)


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [32, 16], "z_dim": 4}})
    return s


def _setup(s, png, objective=None, **props):
    layer = s.doc.layers[0].id
    asset = s.import_asset(png, "target.png")["id"]
    objectives = [{"id": "img", "kind": "image", "asset": asset, **(objective or {})}]
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "sampling": "patches", "patches": 5, "patch_size": 32, "objectives": objectives, **props}})
    return layer, asset


def _train(s, png, steps=2, objective=None, **props):
    layer, asset = _setup(s, png, objective, **props)
    s.train_start(layer)
    s.train_run(60.0, until_step=steps)
    assert s.trainer.message is None, s.trainer.message
    return s.trainer, asset


# ------------------------------------------------------------------ cutting patches


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def test_a_patch_is_an_even_square_of_pixels_filling_its_box(device):
    boxes = torch.tensor([[0.0, 0.0, 0.16, 0.16], [0.42, -0.33, 0.58, -0.17]], device=device)
    points = S.patch_points(boxes, 16)
    assert points.shape == (2, 16, 16, 2)
    assert torch.allclose(points[1].mean(dim=(0, 1)), torch.tensor([0.5, -0.25], device=device), atol=1e-6)
    assert torch.allclose(points[0, 0, 1] - points[0, 0, 0], torch.tensor([0.01, 0.0], device=device), atol=1e-7)
    assert torch.allclose(points[0, 1, 0] - points[0, 0, 0], torch.tensor([0.0, 0.01], device=device), atol=1e-7)
    assert torch.allclose(points[0, 0, 0], torch.tensor([0.005, 0.005], device=device), atol=1e-7)  # pixel centres


def test_patches_are_placed_without_any_overlap(device):
    g = torch.Generator().manual_seed(0)
    for trial in range(20):
        density = torch.rand(40, 60, generator=g).to(device) ** 4  # peaked, as a high emphasis makes it
        sizes = [int(k) for k in torch.randint(3, 12, (16,), generator=g)]
        placed = S.place(density, sizes)
        assert len(placed) >= 8
        boxes = [(x, y, x + k, y + k) for x, y, k in placed]
        for i, a in enumerate(boxes):
            assert 0 <= a[0] and 0 <= a[1] and a[2] <= 60 and a[3] <= 40
            for b in boxes[i + 1 :]:
                assert not _overlap(a, b)


def test_patches_go_where_the_detail_is(device):
    density = torch.zeros(40, 60, device=device)
    density[:, :20] = 1.0  # all of it on the left third
    for _ in range(10):
        for x, y, k in S.place(density, [4] * 10):
            assert x < 20  # every patch touches the part that has something


def test_when_there_is_no_room_left_fewer_patches_are_placed(device):
    density = torch.ones(10, 16, device=device)
    assert len(S.place(density, [10, 10, 10])) == 1
    assert len(S.place(density, [8, 8, 8])) <= 2
    assert S.place(torch.zeros(10, 16, device=device), [3, 3]) == []  # nothing is asked for anywhere


def test_a_patch_larger_than_the_area_is_cut_down_to_it(device):
    assert S.place(torch.ones(10, 16, device=device), [50]) == [(0, 0, 10)] or S.place(torch.ones(10, 16, device=device), [50])[0][2] == 10


def test_document_positions_map_back_onto_a_grid(device):
    region = canvas_region(CANVAS, 30, 20)
    positions = torch.rand(50, 2, device=device) * torch.tensor([30.0, 20.0], device=device)
    assert torch.allclose(S.to_grid(region, S.to_document(region, positions)), positions, atol=1e-4)
    assert torch.allclose(S.to_grid(region, region_grid(region, device)[3, 7][None]), torch.tensor([[7.5, 3.5]], device=device), atol=1e-4)


def test_a_coarser_patch_reads_a_coarser_copy_of_the_target(device):
    planes = torch.rand(64, 96, 5, device=device)
    levels = S.pyramid(planes, 3)
    assert [tuple(p.shape) for p in levels] == [(64, 96, 5), (32, 48, 5), (16, 24, 5)]
    assert torch.allclose(levels[1][0, 0], planes[:2, :2].mean(dim=(0, 1)), atol=1e-6)
    assert [S.level(ratio, 3) for ratio in (0.3, 1.0, 1.9, 2.0, 3.9, 4.0, 50.0)] == [0, 0, 0, 1, 1, 2, 2]


# ------------------------------------------------------------------ training on patches


def test_each_patch_is_compared_with_the_same_square_of_the_target(session):
    trainer, _ = _train(session, _place_png())
    look = trainer.look
    count = look["boxes"].shape[0]
    assert count >= 3 and look["target"].shape[:3] == (count, 32, 32) and look["made"].shape == (count, 32, 32, 4)
    aspect = 1.5
    for k in range(count):
        x0, y0, x1, y1 = look["boxes"][k].tolist()
        across, down = ((x0 + x1) / 2 + aspect) / (2 * aspect), ((y0 + y1) / 2 + 1) / 2
        seen = look["target"][k, ..., :3].mean(dim=(0, 1)).tolist()
        assert seen[0] == pytest.approx(across, abs=0.02) and seen[1] == pytest.approx(down, abs=0.02)
    assert look["step"] == trainer.step


def test_a_steps_patches_never_overlap_however_strong_the_emphasis(session):
    trainer, _ = _train(session, _busy_png(), steps=1, patches=12, emphasis=1.0, patch_min=0.08, patch_max=0.2)
    for step in range(2, 10):
        session.train_run(60.0, until_step=step)
        boxes = trainer.look["boxes"].tolist()
        assert len(boxes) >= 6
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                assert not (a[0] < b[2] - 1e-6 and b[0] < a[2] - 1e-6 and a[1] < b[3] - 1e-6 and b[1] < a[3] - 1e-6)


def test_patches_come_in_the_sizes_asked_for_and_differ_within_a_step(session):
    trainer, _ = _train(session, _place_png(), steps=1, patches=10, patch_min=0.1, patch_max=0.4)
    widths = []
    for step in range(2, 8):
        session.train_run(60.0, until_step=step)
        boxes = trainer.look["boxes"]
        sides = (boxes[:, 2] - boxes[:, 0]) / 2.0  # as a share of the canvas's short side, which is 2 units
        assert float(sides.max() / sides.min()) > 1.2  # not all alike
        widths += sides.tolist()
    assert min(widths) >= 0.1 - 0.03 and max(widths) <= 0.4 + 0.03
    assert max(widths) / min(widths) > 2.0


def test_a_smaller_patch_looks_closer_at_the_same_number_of_pixels(session):
    trainer, _ = _train(session, _place_png(), patches=6, patch_min=0.1, patch_max=0.4)
    look = trainer.look
    assert look["target"].shape[1:3] == (32, 32)  # every patch has the same pixels, whatever it covers
    grid_px = pixel_size(canvas_region(session.doc.canvas, 64, 43))
    closest = grid_px / float((look["boxes"][:, 2] - look["boxes"][:, 0]).min() / 32)
    assert look["zoom"][0] <= look["zoom"][1] and look["zoom"][1] == pytest.approx(closest, rel=1e-3)


def test_the_whole_canvas_is_still_looked_at_every_step(session):
    trainer, _ = _train(session, _place_png())
    assert trainer._slice["region"] == canvas_region(session.doc.canvas, 64, 43)


def test_patches_are_cut_where_the_target_is(session):
    trainer, _ = _train(session, _corner_png(), patches=12, patch_size=16, patch_min=0.05, patch_max=0.1)
    boxes = trainer.look["boxes"]
    assert float(boxes[:, 0].min()) > -0.1 and float(boxes[:, 1].min()) > -0.1  # the lower right of the canvas


def test_training_on_patches_brings_the_layer_toward_the_target(session):
    def error():
        target = L.fit_target(session.ctx.assets, asset, 60, 40, "cover", session.device)
        picture = composite_region(session.doc, canvas_region(session.doc.canvas, 60, 40), session.ctx)
        return float(((picture[..., :3] - target[..., :3]) ** 2).mean())

    layer, asset = _setup(session, _place_png(), lr=5e-3)
    session.train_start(layer)
    session.train_run(60.0, until_step=1)
    before = error()
    session.train_run(60.0, until_step=150)
    assert session.trainer.message is None, session.trainer.message
    assert error() < before * 0.6


def test_goals_that_compare_whole_pictures_train_on_patches_too(session):
    layer, asset = _setup(session, _place_png())
    objectives = [
        {"id": "structure", "kind": "image", "asset": asset, "metric": "ssim"},
        {"id": "layout", "kind": "image", "asset": asset, "detail": 0.25},
        {"id": "spectrum", "kind": "spectral", "spectrum": "slope"},
        {"id": "weights", "kind": "anchor"},
    ]
    session.apply({"op": "set_train", "id": layer, "props": {"objectives": objectives}})
    session.train_start(layer)
    session.train_run(60.0, until_step=3)
    assert session.trainer.message is None, session.trainer.message
    assert set(session.trainer.last["objectives"]) == {"structure", "layout", "spectrum", "weights"}
    assert session.trainer.look["target"].shape[0] >= 3


def test_without_a_picture_goal_patches_is_the_plain_grid(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "sampling": "patches", "objectives": [{"id": "spectrum", "kind": "spectral", "spectrum": "slope"}]}})
    session.train_start(layer)
    session.train_run(60.0, until_step=2)
    assert session.trainer.message is None and session.trainer.look is None


@pytest.mark.parametrize("props", [{"patches": 0}, {"patches": 65}, {"patches": 2.5}, {"patch_size": 8}, {"patch_size": 300}, {"patch_min": 0.0}, {"patch_max": 1.5}, {"patch_min": 0.5, "patch_max": 0.2}, {"patch_zoom": 4.0}])
def test_patch_settings_are_checked(session, props):
    with pytest.raises(CommandError):
        session.apply({"op": "set_train", "id": session.doc.layers[0].id, "props": props})


def test_a_project_saved_with_the_first_patch_settings_still_opens(session):
    from cppn_studio.document.serialize import doc_from_json, doc_to_json
    import json

    layer, _ = _setup(session, _place_png())
    data = json.loads(doc_to_json(session.doc))
    data["layers"][0]["train"]["patch_zoom"] = 4.0  # what a short-lived earlier version wrote
    doc = doc_from_json(json.dumps(data))
    assert doc.layers[0].train.patches == 5 and not hasattr(doc.layers[0].train, "patch_zoom")


# ------------------------------------------------------------------ showing the patches


def _sheet(data):
    head, _, body = data["sheet"].partition(",")
    assert head == "data:image/png;base64"
    return Image.open(io.BytesIO(base64.b64decode(body)))


def test_the_patches_of_a_layer_that_is_not_training_are_an_example_of_its_targets(session):
    layer, _ = _setup(session, _place_png())
    data = session.training_patches(layer)
    n = data["count"]
    assert 3 <= n <= 5 and data["size"] == 32 and data["rows"] == 1 and data["step"] is None
    assert _sheet(data).size == (n * 32, 32)
    assert len(data["boxes"]) == n and all(0 <= v <= 1 for box in data["boxes"] for v in box)
    assert len(data["zoom"]) == 2 and data["zoom"][0] <= data["zoom"][1]
    # the picture of each patch is the target at its box
    sheet = np.asarray(_sheet(data).convert("RGB")) / 255
    for k, (x0, y0, x1, y1) in enumerate(data["boxes"]):
        seen = sheet[:, k * 32 : (k + 1) * 32].mean(axis=(0, 1))
        assert seen[0] == pytest.approx((x0 + x1) / 2, abs=0.03) and seen[1] == pytest.approx((y0 + y1) / 2, abs=0.03)


def test_the_patches_of_a_layer_in_training_are_the_ones_its_last_step_used(session):
    trainer, _ = _train(session, _place_png(), steps=3)
    data = session.training_patches(session.doc.layers[0].id)
    assert data["step"] == 3 and data["rows"] == 2 and data["zoom"] == pytest.approx(list(trainer.look["zoom"]), abs=0.01)
    assert _sheet(data).size == (data["count"] * 32, 2 * 32)  # the targets above, what the layer made of each below
    x0, _, x1, _ = trainer.look["boxes"][0].tolist()
    assert data["boxes"][0][0] == pytest.approx((x0 + 1.5) / 3, abs=1e-3) and data["boxes"][0][2] == pytest.approx((x1 + 1.5) / 3, abs=1e-3)


def test_there_are_no_patches_to_show_in_the_other_ways_of_looking(session):
    layer, _ = _setup(session, _place_png(), sampling="scatter")
    assert session.training_patches(layer) == {"count": 0, "drawn": 0, "size": 0, "rows": 0, "step": None, "zoom": None, "boxes": [], "sheet": None}
    with pytest.raises(CommandError):
        session.training_patches("nope")


def test_the_patches_are_served_to_the_ui(session):
    layer, _ = _setup(session, _place_png())
    with TestClient(create_app(session, None, mads_per_sec=1e15), base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client:
        got = client.get(f"/api/layers/{layer}/patches")
        assert got.status_code == 200 and got.json()["count"] >= 3 and got.json()["sheet"].startswith("data:image/png;base64,")
        assert client.get("/api/layers/nope/patches").status_code == 404
    assert all(math.isfinite(v) for v in got.json()["zoom"])


# ------------------------------------------------------------------ drawn patches, and the whole canvas

# document coordinates on the 300 x 200 canvas run from -1.5 to 1.5 across and -1 to 1 down
TALL = [[-0.2, -0.5], [0.2, -0.5], [0.2, 0.5], [-0.2, 0.5]]  # a tall rectangle
TRIANGLE = [[0.5, 0.0], [1.3, 0.0], [0.5, 0.8]]


def test_a_point_is_inside_a_shape_by_the_even_odd_rule(device):
    points = torch.tensor([[0.6, 0.1], [1.2, 0.7], [0.0, 0.0], [0.9, 0.3]])
    inside = S.inside(points, torch.tensor(TRIANGLE))
    assert inside.tolist() == [1.0, 0.0, 0.0, 1.0]


def test_a_drawn_patch_is_in_every_steps_batch_as_a_square_around_its_shape(session):
    trainer, _ = _train(session, _place_png(), steps=3, drawn_patches=[TALL])
    look = trainer.look
    assert look["drawn"] == 1
    assert look["boxes"][0].tolist() == pytest.approx([-0.5, -0.5, 0.5, 0.5], abs=1e-5)  # first, as wide as it is tall
    assert look["boxes"].shape[0] >= 2  # the random ones are still there


def test_pixels_outside_a_drawn_shape_do_not_count(session, monkeypatch):
    from cppn_studio.train.trainer import Trainer

    weights = []
    real = Trainer._loss

    def spy(self, o, rgba, weight, net, target=None):
        if target is not None and rgba.dim() == 3:
            weights.append(weight)
        return real(self, o, rgba, weight, net, target=target)

    monkeypatch.setattr(Trainer, "_loss", spy)
    trainer, _ = _train(session, _place_png(), steps=1, drawn_patches=[TRIANGLE])
    first, points = weights[0], S.patch_points(trainer.look["boxes"][:1], 32)[0]
    expected = S.inside(points.reshape(-1, 2), torch.tensor(TRIANGLE)).reshape(32, 32)
    assert first is not None and torch.equal((first > 0).float().cpu(), expected.cpu())
    assert 0.2 < float(expected.mean()) < 0.8
    assert all(w is None or bool((w > 0).all()) for w in weights[1:])  # the random patches count whole


@pytest.mark.parametrize("whole", [True, False])
def test_with_whole_canvas_off_only_the_patches_are_compared(session, monkeypatch, whole):
    from cppn_studio.train.trainer import Trainer

    on_grid = []
    real = Trainer._loss

    def spy(self, o, rgba, weight, net, target=None):
        if target is None and o.kind == "image":
            on_grid.append(o.id)
        return real(self, o, rgba, weight, net, target=target)

    monkeypatch.setattr(Trainer, "_loss", spy)
    trainer, _ = _train(session, _place_png(), steps=2, whole_canvas=whole)
    assert len(on_grid) == (2 if whole else 0)
    assert math.isfinite(trainer.last["total"])


def test_drawn_patches_are_kept_in_the_project_and_shown(session):
    from cppn_studio.document.serialize import doc_from_json, doc_to_json

    layer, _ = _setup(session, _place_png(), drawn_patches=[TALL, TRIANGLE], whole_canvas=False)
    doc = doc_from_json(doc_to_json(session.doc))
    assert doc.layers[0].train.drawn_patches == [TALL, TRIANGLE] and doc.layers[0].train.whole_canvas is False
    data = session.training_patches(layer)
    assert data["drawn"] == 2 and data["boxes"][0] == pytest.approx([(1.5 - 0.5) / 3, 0.25, (1.5 + 0.5) / 3, 0.75], abs=1e-3)


def test_drawing_a_patch_is_one_undo_step(session):
    layer, _ = _setup(session, _place_png())
    session.apply({"op": "set_train", "id": layer, "props": {"drawn_patches": [TALL]}})
    session.undo()
    assert session.doc.layers[0].train.drawn_patches == []


def test_a_project_from_before_drawn_patches_opens_with_none(session):
    from cppn_studio.document.serialize import doc_from_json, doc_to_json
    import json

    layer, _ = _setup(session, _place_png())
    data = json.loads(doc_to_json(session.doc))
    del data["layers"][0]["train"]["drawn_patches"], data["layers"][0]["train"]["whole_canvas"]
    train = doc_from_json(json.dumps(data)).layers[0].train
    assert train.drawn_patches == [] and train.whole_canvas is True


@pytest.mark.parametrize(
    "props",
    [
        {"drawn_patches": [[[0, 0], [1, 0]]]},  # two points are no shape
        {"drawn_patches": [[[0, 0], [1, 0], [float("nan"), 1]]]},
        {"drawn_patches": [[[0, 0], [1, 0], [1]]]},
        {"drawn_patches": [[[0, 0], [0, 0], [0, 0]]]},  # nothing inside
        {"drawn_patches": [TALL] * 33},
        {"drawn_patches": [[[0, 0]] * 2 + [[1, 1]] * 600]},
        {"drawn_patches": "square"},
        {"whole_canvas": "yes"},
    ],
)
def test_drawn_patches_are_checked(session, props):
    with pytest.raises(CommandError):
        session.apply({"op": "set_train", "id": session.doc.layers[0].id, "props": props})
