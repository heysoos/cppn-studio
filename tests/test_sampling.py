"""Where training looks: the whole canvas on an even grid (the default), a grid fitted to the
target's area, or points scattered toward where the target has detail."""

import io
import math

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import Canvas
from cppn_studio.net.coords import canvas_region, region_grid
from cppn_studio.train import losses as L
from cppn_studio.train import sampling as S
from cppn_studio.train import trainer as trainer_module

CANVAS = Canvas(300, 200)


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _corner_png(w=150, h=100):
    """A colourful patch in the lower right quarter of a canvas-shaped image, transparent elsewhere."""
    y, x = np.mgrid[0:h, 0:w]
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = x * 255 // w, y * 255 // h, 128
    arr[h // 2 + 10 : h - 5, w // 2 + 10 : w - 10, 3] = 255
    return _png(arr)


def _half_busy_png(w=150, h=100):
    """Flat grey on the left, fine noise on the right."""
    arr = np.full((h, w, 3), 128, np.uint8)
    arr[:, w // 2 :] = np.random.default_rng(0).integers(0, 255, (h, w - w // 2, 3), dtype=np.uint8)
    return _png(arr)


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [32, 16], "z_dim": 4}})
    return s


def _train(s, asset_png, steps=3, objective=None, **props):
    layer = s.doc.layers[0].id
    asset = s.import_asset(asset_png, "target.png")["id"]
    objectives = [{"id": "img", "kind": "image", "asset": asset, **(objective or {})}]
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "objectives": objectives, **props}})
    s.train_start(layer)
    s.train_run(60.0, until_step=steps)
    assert s.trainer.message is None, s.trainer.message
    return s.trainer, asset


# ------------------------------------------------------------------ the area a target covers


def test_a_grid_fitted_to_part_of_the_canvas_keeps_to_the_canvas_pixel_grid(device):
    cover = torch.zeros(43, 64, dtype=torch.bool)
    cover[22:40, 34:60] = True
    region, crop = S.focus(CANVAS, cover, 64, 43)
    wv, hv, x0, y0 = crop
    assert max(region.width, region.height) in (63, 64, 65)  # the long side is still the training resolution
    assert wv > 64 * 2  # so the same pixels now look at a part of the canvas more than twice as closely
    whole = region_grid(canvas_region(CANVAS, wv, hv), device)
    assert torch.equal(region_grid(region, device), whole[y0 : y0 + region.height, x0 : x0 + region.width])
    # everything the target covers is inside it
    marked = region_grid(canvas_region(CANVAS, 64, 43), device)[cover.to(device)]
    assert float(marked[:, 0].min()) >= region.x0 and float(marked[:, 0].max()) <= region.x1
    assert float(marked[:, 1].min()) >= region.y0 and float(marked[:, 1].max()) <= region.y1


def test_a_target_that_covers_the_canvas_or_nothing_leaves_the_grid_as_it_was():
    for cover in (torch.ones(43, 64, dtype=torch.bool), torch.zeros(43, 64, dtype=torch.bool)):
        region, crop = S.focus(CANVAS, cover, 64, 43)
        assert crop is None and region == canvas_region(CANVAS, 64, 43)


def test_the_grid_is_not_magnified_without_limit():
    cover = torch.zeros(43, 64, dtype=torch.bool)
    cover[20, 30] = True
    region, crop = S.focus(CANVAS, cover, 64, 43)
    assert crop[0] <= 64 * S.MAX_ZOOM + 1 and region.width >= 2 and region.height >= 2


def test_canvas_sampling_trains_on_the_whole_canvas(session):
    trainer, _ = _train(session, _corner_png(), sampling="grid")
    assert trainer._slice["region"] == canvas_region(session.doc.canvas, 64, 43)


def test_new_layers_sample_the_target_by_default():
    from cppn_studio.document.model import TrainSpec

    assert TrainSpec().sampling == "area"


def test_a_file_from_before_sampling_keeps_the_whole_canvas():
    from cppn_studio.document.serialize import train_spec

    assert train_spec({"objectives": []}).sampling == "grid"
    assert train_spec({"objectives": [], "sampling": "area"}).sampling == "area"


def test_target_sampling_without_a_picture_goal_uses_the_whole_canvas(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "objectives": []}})
    assert session.doc.layers[0].train.sampling == "area"
    got = session.training_samples(layer)
    assert got["box"] == [0.0, 0.0, 1.0, 1.0]


def test_target_area_sampling_trains_on_the_part_the_target_covers(session):
    trainer, asset = _train(session, _corner_png(), sampling="area")
    region, (wv, hv, x0, y0) = trainer._slice["region"], trainer._slice["crop"]
    assert region.x0 > 0 and region.y0 > 0  # the lower right of the canvas
    assert max(region.width, region.height) in (63, 64, 65)
    # what it is compared against there is that same part of the target
    objective = session.doc.layers[0].train.objectives[0]
    target = trainer._target(objective, region.width, region.height)
    whole = L.fit_target(session.ctx.assets, asset, wv, hv, "cover", session.device)
    assert torch.allclose(target[..., :4], whole[y0 : y0 + region.height, x0 : x0 + region.width], atol=1e-6)
    assert float(target[..., 3].mean()) > 0.5  # most of the grid is on the target now


def test_a_structure_goal_under_scatter_trains_on_the_part_the_target_covers(session):
    # Structure (SSIM) compares neighbourhoods, so it cannot use scattered points: it keeps a grid,
    # but the one fitted to the target, not the whole canvas
    trainer, _ = _train(session, _corner_png(), sampling="scatter", objective={"metric": "ssim"})
    region = trainer._slice["region"]
    assert region.x0 > 0 and region.y0 > 0
    got = session.training_samples(session.doc.layers[0].id)
    assert got["sampling"] == "area" and got["box"][0] > 0 and got["box"][1] > 0


def test_target_area_sampling_keeps_training_with_a_finite_loss(session):
    trainer, _ = _train(session, _corner_png(), steps=3, sampling="area")
    first = trainer.last["total"]
    session.train_run(60.0, until_step=60)
    assert math.isfinite(first) and math.isfinite(trainer.last["total"]) and trainer.step >= 60


def test_a_goal_that_needs_the_whole_canvas_keeps_the_whole_canvas(session):
    session.apply({"op": "set_net", "id": session.doc.layers[0].id, "props": {"output": "rgba"}})
    trainer, _ = _train(session, _corner_png(), sampling="area", objective={"outside": "clear"})
    assert trainer._slice["crop"] is None and trainer._slice["region"] == canvas_region(session.doc.canvas, 64, 43)


def test_target_area_sampling_follows_the_layers_mask_when_asked(session):
    layer = session.doc.layers[0].id
    mask = np.zeros((100, 150), np.uint8)
    mask[:50, :75] = 255  # the layer shows in the upper left only
    session.apply({"op": "set_mask", "id": layer, "mask": {"asset": session.import_asset(_png(mask), "mask.png")["id"], "channel": "luma"}})
    trainer, _ = _train(session, _half_busy_png(), sampling="area", mask_aware=True)
    region = trainer._slice["region"]
    assert region.x1 < 0.2 and region.y1 < 0.2 and region.x0 < -1.0


# ------------------------------------------------------------------ scattered points


def test_points_and_what_they_are_compared_with_come_from_the_same_place(device):
    region = canvas_region(CANVAS, 30, 20)
    planes = torch.rand(20, 30, 5, device=device)
    ys, xs = torch.meshgrid(torch.arange(20, device=device) + 0.5, torch.arange(30, device=device) + 0.5, indexing="ij")
    centres = torch.stack([xs, ys], dim=-1).reshape(-1, 2)
    assert torch.allclose(S.to_document(region, centres), region_grid(region, device).reshape(-1, 2), atol=1e-6)
    assert torch.allclose(S.read(planes, centres), planes.reshape(-1, 5), atol=1e-6)
    # between two pixels it reads a blend of the two, never a pixel from somewhere else
    between = torch.tensor([[11.0, 7.5]], device=device)
    assert torch.allclose(S.read(planes, between)[0], (planes[7, 10] + planes[7, 11]) / 2, atol=1e-6)


def test_points_are_only_drawn_where_something_is_asked_for(device):
    cover = torch.zeros(20, 30, device=device)
    cover[5:15, 10:20] = 1
    points = S.draw(S.density(cover, torch.ones(20, 30, device=device), 0.5), 4000)
    assert points.shape == (4000, 2)
    assert float(points[:, 0].min()) >= 10 and float(points[:, 0].max()) <= 20
    assert float(points[:, 1].min()) >= 5 and float(points[:, 1].max()) <= 15


def test_emphasis_moves_points_toward_detail(device):
    g = torch.Generator().manual_seed(0)
    picture = torch.full((40, 60, 3), 0.5)
    picture[:, 30:] = torch.rand(40, 30, 3, generator=g)
    picture = picture.to(device)
    cover, detail = torch.ones(40, 60, device=device), S.detail(picture)

    def share_on_the_busy_half(emphasis):
        points = S.draw(S.density(cover, detail, emphasis), 20000)
        return float((points[:, 0] >= 30).float().mean())

    assert share_on_the_busy_half(0.0) == pytest.approx(0.5, abs=0.03)
    assert share_on_the_busy_half(0.5) > 0.65
    assert 0.85 < share_on_the_busy_half(1.0) < 1.0  # flat parts are never left out entirely


def test_scattered_sampling_trains_the_layer_toward_the_target(session):
    def error():
        asset = session.doc.layers[0].train.objectives[0].asset
        target = L.fit_target(session.ctx.assets, asset, 60, 40, "cover", session.device)
        picture = composite_region(session.doc, canvas_region(session.doc.canvas, 60, 40), session.ctx)
        return float(((picture[..., :3] - target[..., :3]) ** 2).mean())

    y, x = np.mgrid[0:100, 0:150]
    smooth = np.stack([x * 255 // 150, y * 255 // 100, 255 - x * 255 // 150], -1).astype(np.uint8)
    trainer, _ = _train(session, _png(smooth), steps=1, sampling="scatter")
    before = error()
    session.train_run(60.0, until_step=150)
    assert trainer.message is None, trainer.message
    assert error() < before * 0.6


def test_points_per_step_sets_how_many_points_a_step_uses(session, monkeypatch):
    seen = []
    real = trainer_module.build_inputs

    def spy(spec, lxy, *args, **kwargs):
        seen.append(lxy.shape[0])
        return real(spec, lxy, *args, **kwargs)

    monkeypatch.setattr(trainer_module, "build_inputs", spy)
    _train(session, _half_busy_png(), steps=2, sampling="scatter", points=1000)
    assert seen[-1] == 1000
    seen.clear()
    session.apply({"op": "set_train", "id": session.doc.layers[0].id, "props": {"points": 0}})
    session.train_run(60.0, until_step=4)
    assert seen[-1] == 64 * 43  # 0: as many as the even grid has


def test_scattered_sampling_keeps_to_the_targets_area(session, monkeypatch):
    seen = []
    real = trainer_module.to_layer_space

    def spy(xy, transform):
        seen.append(xy)
        return real(xy, transform)

    monkeypatch.setattr(trainer_module, "to_layer_space", spy)
    _train(session, _corner_png(), steps=2, sampling="scatter", points=2000)
    points = next(xy for xy in reversed(seen) if xy.shape == (2000, 2))
    assert float(points[:, 0].min()) > 0 and float(points[:, 1].min()) > 0  # the lower right quarter


def test_a_goal_that_needs_a_whole_picture_is_still_trained_on_the_grid(session):
    layer = session.doc.layers[0].id
    asset = session.import_asset(_half_busy_png(), "target.png")["id"]
    objectives = [{"id": "points", "kind": "image", "asset": asset}, {"id": "picture", "kind": "image", "asset": asset, "metric": "ssim"}, {"id": "spectrum", "kind": "spectral", "spectrum": "slope"}]
    session.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "sampling": "scatter", "objectives": objectives}})
    session.train_start(layer)
    session.train_run(60.0, until_step=3)
    assert session.trainer.message is None, session.trainer.message
    assert set(session.trainer.last["objectives"]) == {"points", "picture", "spectrum"}


def test_points_per_step_can_go_up_to_about_four_million(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"points": 4_000_000}})
    assert session.doc.layers[0].train.points == 4_000_000
    with pytest.raises(CommandError):
        session.apply({"op": "set_train", "id": layer, "props": {"points": 5_000_000}})


def test_running_out_of_memory_says_what_to_lower(session, monkeypatch):
    def too_much(*args, **kwargs):
        raise torch.OutOfMemoryError()

    layer = session.doc.layers[0].id
    asset = session.import_asset(_half_busy_png(), "target.png")["id"]
    session.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "sampling": "scatter", "objectives": [{"id": "img", "kind": "image", "asset": asset}]}})
    monkeypatch.setattr(S, "draw", too_much)
    session.train_start(layer)
    session.train_run(60.0, until_step=2)
    assert session.trainer.status == "stopped"
    assert "points per step" in session.trainer.message and "resolution" in session.trainer.message


def test_while_a_layer_trains_the_sampling_picture_gets_the_points_each_step_really_drew(session):
    trainer, _ = _train(session, _corner_png(), steps=2, sampling="scatter", points=3000)
    layer = session.doc.layers[0].id
    first = session.training_samples(layer, 400)
    assert first["sampling"] == "scatter" and len(first["points"]) == 400 and first["count"] == 3000
    step, region, spots = trainer.spots
    assert step == trainer.step
    x, y = S.to_document(region, spots[:1])[0].tolist()
    assert first["points"][0] == pytest.approx([(x + 1.5) / 3, (y + 1) / 2], abs=1e-3)  # the very points, as fractions of the canvas
    session.train_run(60.0, until_step=3)
    assert session.training_samples(layer, 400)["points"] != first["points"]  # and they are new every step
    assert all(px > 0.5 and py > 0.5 for px, py in first["points"])  # where the target is: its lower right
    session.train_stop()
    session.apply({"op": "set_train", "id": layer, "props": {"sampling": "grid"}})
    assert session.training_samples(layer)["sampling"] == "grid"
