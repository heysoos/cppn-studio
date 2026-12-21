"""Editing the pixels of a layer that was moved, scaled, turned, stretched or flipped: the layer stays
where it is (its transform is kept), and its pixels off the canvas stay too. Where an edit needs
room the raster does not have, the raster grows in its own space."""

import math

import numpy as np
import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.assets.sample import raster_frame, sample_image
from cppn_studio.document.model import Transform
from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, validate
from cppn_studio.net.coords import canvas_region
from cppn_studio.render.layer import render_layer

TURNED = {"tx": 0.3, "ty": -0.1, "rotation": 0.5, "scale_x": 0.6, "scale_y": 0.6}
STRETCHED = {"tx": 0.2, "ty": 0.1, "rotation": 0.3, "scale_x": 1.4, "scale_y": -0.5}  # and flipped


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 60, "height_px": 40}})
    s.new_history()
    return s


def _layer(s, layer_id):
    return next(l for l in s.doc.layers if l.id == layer_id)


def _shown(s, layer_id, size=(60, 40)) -> np.ndarray:
    """The layer as the canvas shows it, (H, W, 4)."""
    with torch.no_grad():
        return render_layer(_layer(s, layer_id), s.doc.canvas, canvas_region(s.doc.canvas, *size), s.ctx).cpu().numpy()


def _blob(s, transform):
    """A pixel layer with a white square in the middle of its raster, then moved by `transform`."""
    layer = s.apply({"op": "add_pixels"})
    s.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ffffff", "selection": {"shape": "rect", "box": [-0.3, -0.3, 0.3, 0.3]}})
    s.apply({"op": "set_layer", "id": layer, "props": {"transform": transform}})
    return layer


def _transform(s, layer_id) -> dict:
    t = _layer(s, layer_id).transform
    return {"tx": t.tx, "ty": t.ty, "rotation": t.rotation, "scale_x": t.scale_x, "scale_y": t.scale_y}


def _close(a: dict, b: dict) -> bool:
    return all(math.isclose(a[k], b[k], abs_tol=1e-9) for k in a)


@pytest.mark.parametrize("transform", [TURNED, STRETCHED])
def test_a_fill_keeps_the_layer_where_it_is_and_covers_the_canvas(session, transform):
    layer = _blob(session, transform)
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ff0000"})
    assert _close(_transform(session, layer), transform)
    shown = _shown(session, layer)[2:-2, 2:-2]  # (the canvas's own edge is softened by the coarse test render)
    assert shown[..., 3].min() > 0.99  # the whole canvas is filled, though the layer was smaller and turned
    assert np.allclose(shown[..., 0], 1.0, atol=0.01) and shown[..., 1].max() < 0.01


def test_a_fill_in_a_selection_lands_there_on_a_turned_layer(session):
    layer = _blob(session, TURNED)
    before = _shown(session, layer, (300, 200))
    # the left edge of the canvas: outside the turned, smaller layer's raster
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#00ff00", "selection": {"shape": "rect", "box": [-1.5, -1.0, -1.0, 1.0]}})
    assert _close(_transform(session, layer), TURNED)
    shown = _shown(session, layer, (300, 200))
    xs = (np.arange(300) + 0.5) / 300 * 3 - 1.5  # canvas x of each column
    inside, outside = (xs < -1.02) & (xs > -1.49), xs > -0.98  # (the canvas's own edge pixels are softened by the sampling)
    assert shown[1:-1, inside, 3].min() > 0.99 and shown[1:-1, inside, 1].min() > 0.99
    assert np.allclose(shown[:, outside], before[:, outside], atol=0.02)  # the rest as it was


def test_a_fill_keeps_the_pixels_off_the_canvas(session):
    layer = _blob(session, {"tx": 1.4, "ty": 0.0, "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0})
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#0000ff", "selection": {"shape": "rect", "box": [-1.5, -1.0, -1.2, 1.0]}})
    got = _layer(session, layer)
    assert got.transform.tx == 1.4
    # the white square is at layer x -0.3 to 0.3: canvas x 1.1 to 1.7, half off the right edge
    px = session.ctx.assets.image(got.asset)
    h, w = px.shape[:2]
    x0, y0, x1, y1 = raster_frame(w, h, 1.5, got.frame)
    col = int((0.25 - x0) / (x1 - x0) * w)  # layer x 0.25: canvas x 1.65, off the canvas
    row = int((0.0 - y0) / (y1 - y0) * h)
    assert tuple(px[row, col]) == (255, 255, 255, 255)


def test_undo_and_redo_of_a_fill_on_a_turned_layer(session):
    layer = _blob(session, TURNED)
    before, frame = _shown(session, layer), _layer(session, layer).frame
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ff0000"})
    after = _shown(session, layer)
    session.undo()
    assert _layer(session, layer).frame == frame and np.allclose(_shown(session, layer), before)
    session.redo()
    assert np.allclose(_shown(session, layer), after) and _close(_transform(session, layer), TURNED)


@pytest.mark.parametrize("transform", [TURNED, STRETCHED])
def test_a_stroke_beyond_a_moved_layer_keeps_it_where_it_is(session, transform):
    layer = _blob(session, transform)
    before = _shown(session, layer)
    # a dot near the top left corner of the canvas: outside the layer's raster
    at = (-1.3, -0.8)
    session.apply({"op": "paint", "id": layer, "on": "layer", "points": [list(at)], "size": 0.3, "colour": "#ff0000"})
    assert _close(_transform(session, layer), transform)
    shown = _shown(session, layer, (300, 200))
    to_px = lambda x, y: (int((y + 1) / 2 * 200), int((x + 1.5) / 3 * 300))  # noqa: E731
    r, c = to_px(*at)
    assert shown[r, c, 3] > 0.99 and shown[r, c, 0] > 0.99
    # round on the canvas, also on a stretched layer: painted at 0.8 of the radius, clear at 1.3
    for dx, dy in ((0.12, 0), (0, 0.12), (-0.12, 0), (0, -0.12)):
        assert shown[to_px(at[0] + dx, at[1] + dy)][3] > 0.9
    for dx, dy in ((0.2, 0), (0, 0.2), (-0.2, 0), (0, -0.2)):
        assert shown[to_px(at[0] + dx, at[1] + dy)][3] < 0.1
    # the white square is untouched
    centre = _shown(session, layer)
    assert np.allclose(centre[15:25, 25:35], before[15:25, 25:35], atol=0.02)


def test_a_stroke_on_a_stretched_layer_inside_its_raster_keeps_it(session):
    layer = _blob(session, STRETCHED)
    session.apply({"op": "paint", "id": layer, "on": "layer", "points": [[0.2, 0.1], [0.4, 0.1]], "size": 0.1, "colour": "#ff0000"})
    assert _close(_transform(session, layer), STRETCHED)


def test_apply_mask_on_a_moved_pixel_layer_keeps_it_where_it_is(session):
    layer = _blob(session, TURNED)
    session.apply({"op": "clear", "id": layer, "on": "mask", "selection": {"shape": "rect", "box": [0.0, -1.0, 1.5, 1.0]}})
    before = _shown(session, layer)
    with torch.no_grad():
        from cppn_studio.render.layer import render_mask
        hidden = render_mask(_layer(session, layer), session.doc.canvas, canvas_region(session.doc.canvas, 60, 40), session.ctx).cpu().numpy()
    session.apply({"op": "apply_mask", "id": layer})
    got = _layer(session, layer)
    assert got.mask is None and _close(_transform(session, layer), TURNED)
    shown = _shown(session, layer)
    assert np.abs(shown[..., 3] - before[..., 3] * hidden).max() < 0.08


def test_a_frame_places_the_raster_and_is_saved(session):
    layer = _blob(session, TURNED)
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ff0000"})
    frame = _layer(session, layer).frame
    assert frame is not None and len(frame) == 4
    again = doc_from_json(doc_to_json(session.doc))
    assert next(l for l in again.layers if l.id == layer).frame == frame
    bad = doc_from_json(doc_to_json(session.doc))
    next(l for l in bad.layers if l.id == layer).frame = [0.5, 0.0, 0.1, 1.0]
    with pytest.raises(DocumentError):
        validate(bad)


def test_sample_image_reads_a_raster_in_its_frame(session):
    asset = session.ctx.assets.add_array(np.full((10, 20, 4), 255, np.uint8))
    xy = torch.tensor([[[2.5, 3.5], [1.5, 3.5], [3.5, 3.5], [2.5, 4.6]]])
    got = sample_image(session.ctx.assets, asset, xy, 1.5, 0.01, frame=(2.0, 3.0, 3.0, 4.5))
    assert got[0, 0, 3] == 1.0 and got[0, 1, 3] == 0.0 and got[0, 2, 3] == 0.0 and got[0, 3, 3] == 0.0


@pytest.mark.parametrize("mode", ["fit", "keep"])
def test_a_grown_layer_keeps_its_place_when_the_canvas_changes_shape(session, mode):
    layer = _blob(session, TURNED)
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ff0000", "selection": {"shape": "rect", "box": [-1.5, -1.0, -1.0, 1.0]}})
    plain = session.apply({"op": "add_pixels"})  # a raster still fitted to the canvas, for comparison
    session.apply({"op": "fill", "id": plain, "on": "layer", "colour": "#ffffff", "selection": {"shape": "rect", "box": [-0.3, -0.3, 0.3, 0.3]}})
    session.apply({"op": "set_layer", "id": plain, "props": {"transform": TURNED}})
    session.apply({"op": "set_canvas", "props": {"width_px": 40, "height_px": 40}, "layers": mode})
    grown, fitted = _shown(session, layer, (200, 200)), _shown(session, plain, (200, 200))
    # the white square sits in the same place on both: the grown one did not drift or change size
    assert fitted[..., 1].max() > 0.9 and np.abs(grown[..., 1] * grown[..., 3] - fitted[..., 1] * fitted[..., 3])[60:140, 60:140].max() < 0.05


def test_apply_mask_on_a_moved_imported_image_keeps_it_where_it_is(session):
    asset = session.ctx.assets.add_array(np.full((200, 300, 4), 200, np.uint8))
    layer = session.apply({"op": "add_image", "asset": asset})
    session.apply({"op": "set_layer", "id": layer, "props": {"transform": {**TURNED, "tx": 1.2}}})
    session.apply({"op": "clear", "id": layer, "on": "mask", "selection": {"shape": "rect", "box": [0.9, -1.0, 1.5, 1.0]}})
    before = _shown(session, layer)
    with torch.no_grad():
        from cppn_studio.render.layer import render_mask
        hidden = render_mask(_layer(session, layer), session.doc.canvas, canvas_region(session.doc.canvas, 60, 40), session.ctx).cpu().numpy()
    assert (before[..., 3] * hidden).max() > 0.7 and (before[..., 3] * (1 - hidden)).max() > 0.7  # some shows, some is hidden
    session.apply({"op": "apply_mask", "id": layer})
    got = _layer(session, layer)
    assert got.mask is None and got.transform.tx == 1.2 and session.ctx.assets.size(got.asset) == (300, 200)
    xs = (np.arange(60) + 0.5) / 60 * 3 - 1.5
    away = (np.abs(xs - 0.9) > 0.06) & (xs < 1.44)  # (a hard edge is softened differently by the coarse test render)
    assert np.abs(_shown(session, layer)[..., 3] - before[..., 3] * hidden)[:, away].max() < 0.08


def _off_canvas_pixel(session, layer):
    """The raster pixel at layer point (0.25, 0): canvas x 1.65 for a layer moved 1.4 right, off the canvas."""
    got = _layer(session, layer)
    px = session.ctx.assets.image(got.asset)
    h, w = px.shape[:2]
    x0, y0, x1, y1 = raster_frame(w, h, 1.5, got.frame)
    return tuple(px[int((0.0 - y0) / (y1 - y0) * h), int((0.25 - x0) / (x1 - x0) * w)])


@pytest.mark.parametrize("selection", [None, {"shape": "rect", "box": [-1.5, -1.0, -1.2, 1.0], "invert": True}])
def test_a_fill_with_no_selection_or_an_inverted_one_fills_the_canvas_only(session, selection):
    # as in Photoshop: everything is the canvas; pixels hanging off it are left alone
    layer = _blob(session, {"tx": 1.4, "ty": 0.0, "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0})
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#0000ff", **({"selection": selection} if selection else {})})
    assert _off_canvas_pixel(session, layer) == (255, 255, 255, 255)
    shown = _shown(session, layer)
    assert shown[5:35, 30:55, 2].min() > 0.99 and shown[5:35, 30:55, 0].max() < 0.01  # the canvas is blue


def test_a_clear_with_an_inverted_selection_keeps_the_pixels_off_the_canvas(session):
    layer = _blob(session, {"tx": 1.4, "ty": 0.0, "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0})
    session.apply({"op": "clear", "id": layer, "on": "layer", "selection": {"shape": "rect", "box": [-1.5, -1.0, -1.2, 1.0], "invert": True}})
    assert _off_canvas_pixel(session, layer) == (255, 255, 255, 255)
    assert _shown(session, layer)[1:-1, 1:-1, 3].max() < 0.01  # all of it on the canvas is gone
