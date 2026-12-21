"""Edits on a layer that hangs off the canvas: the canvas is everything there is to edit (as in
Photoshop), and what lies off it, of the layer's pixels or of its mask, stays as it was."""

import numpy as np
import pytest
import torch

from cppn_studio.app.session import Session
from cppn_studio.assets.sample import raster_frame
from cppn_studio.net.coords import canvas_region
from cppn_studio.render.layer import render_layer, render_mask

MOVED = {"tx": 1.0, "ty": 0.0, "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0}
HOME = {"tx": 0.0, "ty": 0.0, "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0}


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 60, "height_px": 40}})
    s.new_history()
    return s


def _layer(s, layer_id):
    return next(l for l in s.doc.layers if l.id == layer_id)


def _mask(s, layer_id, size=(300, 200)) -> np.ndarray:
    with torch.no_grad():
        return render_mask(_layer(s, layer_id), s.doc.canvas, canvas_region(s.doc.canvas, *size), s.ctx).cpu().numpy()


def _at(x, y, size=(300, 200)):
    """The (row, column) of canvas point (x, y) in a render of `size` (the canvas is 3 by 2)."""
    return int((y + 1) / 2 * size[1]), int((x + 1.5) / 3 * size[0])


EDITS = {
    "fill": {"op": "fill", "on": "mask", "colour": "#000000", "selection": {"shape": "rect", "box": [-1.5, -1.0, -1.2, 1.0]}},
    "clear": {"op": "clear", "on": "mask", "selection": {"shape": "rect", "box": [-1.5, -1.0, -1.2, 1.0]}},
    "paint": {"op": "paint", "points": [[-1.35, 0.0]], "size": 0.2, "erase": True},
    "paint inside": {"op": "paint", "points": [[0.0, 0.5]], "size": 0.2, "erase": True},
}


@pytest.mark.parametrize("edit", list(EDITS))
@pytest.mark.parametrize("kind", ["cppn", "pixels"])
def test_a_mask_edit_on_a_moved_layer_keeps_the_mask_off_the_canvas(session, edit, kind):
    layer = session.apply({"op": "add_cppn"} if kind == "cppn" else {"op": "add_pixels"})
    # a hidden spot at canvas x 1.05, then the layer moves 1 right: the spot is off the canvas
    session.apply({"op": "clear", "id": layer, "on": "mask", "selection": {"shape": "rect", "box": [0.9, -0.3, 1.2, 0.3]}})
    assert _mask(session, layer)[_at(1.05, 0.0)] < 0.05
    session.apply({"op": "set_layer", "id": layer, "props": {"transform": MOVED}})
    session.apply({**EDITS[edit], "id": layer})
    hidden = (-1.35, 0.0) if edit != "paint inside" else (0.0, 0.5)
    assert _mask(session, layer)[_at(*hidden)] < 0.1  # the edit landed
    session.apply({"op": "set_layer", "id": layer, "props": {"transform": HOME}})
    shown = _mask(session, layer)
    assert shown[_at(1.05, 0.0)] < 0.05  # the spot that was off the canvas is still hidden
    assert shown[_at(0.0, -0.5)] > 0.95 and shown[_at(-0.5, 0.0)] > 0.95  # and the rest still shows


def _blob(s, transform):
    layer = s.apply({"op": "add_pixels"})
    s.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ffffff", "selection": {"shape": "rect", "box": [-0.3, -0.3, 0.3, 0.3]}})
    s.apply({"op": "set_layer", "id": layer, "props": {"transform": transform}})
    return layer


def _raster_at(s, layer_id, lx, ly):
    got = _layer(s, layer_id)
    px = s.ctx.assets.image(got.asset)
    h, w = px.shape[:2]
    x0, y0, x1, y1 = raster_frame(w, h, 1.5, got.frame)
    return tuple(int(v) for v in px[int((ly - y0) / (y1 - y0) * h), int((lx - x0) / (x1 - x0) * w)])


@pytest.mark.parametrize("erase", [False, True])
def test_a_stroke_at_the_canvas_edge_stops_there(session, erase):
    # the white square sits at canvas x 1.1 to 1.7: half off the right edge
    layer = _blob(session, {"tx": 1.4, "ty": 0.0, "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0})
    session.apply({"op": "paint", "id": layer, "on": "layer", "points": [[1.45, 0.0]], "size": 0.5, "colour": "#ff0000", "erase": erase})
    assert _raster_at(session, layer, 0.2, 0.0) == (255, 255, 255, 255)  # canvas x 1.6: off the canvas, untouched
    on = _raster_at(session, layer, 0.0, 0.0)  # canvas x 1.4: painted
    assert on[3] < 10 if erase else on == (255, 0, 0, 255)


def test_a_mask_stroke_at_the_canvas_edge_stops_there(session):
    layer = session.apply({"op": "add_cppn"})
    session.apply({"op": "clear", "id": layer, "on": "mask", "selection": {"shape": "rect", "box": [-0.1, -0.1, 0.1, 0.1]}})
    session.apply({"op": "set_layer", "id": layer, "props": {"transform": MOVED}})
    session.apply({"op": "paint", "id": layer, "points": [[1.45, 0.0]], "size": 0.5, "erase": True})
    session.apply({"op": "set_layer", "id": layer, "props": {"transform": HOME}})
    shown = _mask(session, layer)
    assert shown[_at(0.45, 0.0)] < 0.1  # canvas x 1.45 when moved: painted
    assert shown[_at(0.65, 0.0)] > 0.95  # canvas x 1.65 when moved: off the canvas, untouched


def test_apply_mask_from_another_layer_keeps_a_moved_pixel_layer_where_it_is(session):
    source = session.apply({"op": "add_pixels"})
    session.apply({"op": "fill", "id": source, "on": "layer", "colour": "#ffffff", "selection": {"shape": "rect", "box": [-1.5, -1.0, 0.0, 1.0]}})
    turned = {"tx": 0.3, "ty": -0.1, "rotation": 0.5, "scale_x": 0.6, "scale_y": 0.6}
    layer = _blob(session, turned)
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#00ff00"})  # all of the canvas
    session.apply({"op": "set_mask", "id": layer, "mask": {"layer": source, "channel": "alpha"}})
    with torch.no_grad():
        before = render_layer(_layer(session, layer), session.doc.canvas, canvas_region(session.doc.canvas, 60, 40), session.ctx)
        before = before[..., 3] * render_mask(_layer(session, layer), session.doc.canvas, canvas_region(session.doc.canvas, 60, 40), session.ctx)
    frame = _layer(session, layer).frame
    session.apply({"op": "apply_mask", "id": layer})
    got = _layer(session, layer)
    assert got.mask is None and got.transform.tx == 0.3 and got.transform.rotation == 0.5 and got.frame == frame
    with torch.no_grad():
        after = render_layer(got, session.doc.canvas, canvas_region(session.doc.canvas, 60, 40), session.ctx)[..., 3]
    cols = np.r_[0:28, 32:60]  # away from the mask's hard edge at x 0 (sampled differently)
    assert np.abs(after.cpu().numpy() - before.cpu().numpy())[1:-1, cols].max() < 0.08
