"""A round brush is round on the canvas, whatever the placement of the layer or mask it paints:
moved, turned, stretched, flipped, or a raster whose own pixels are not square."""

import math

import numpy as np
import pytest
import torch

from cppn_studio.app.session import Session
from cppn_studio.net.coords import Region
from cppn_studio.render.layer import render_layer, render_mask

PLACES = {
    "home": {},
    "turned": {"tx": 0.1, "rotation": 0.5, "scale_x": 0.8, "scale_y": 0.8},
    "stretched": {"scale_x": 1.6, "scale_y": 0.6},
    "stretched, turned": {"tx": 0.1, "rotation": 0.7, "scale_x": 0.7, "scale_y": 1.5},
    "flipped": {"scale_x": -1.0},
    "flipped, stretched": {"rotation": 0.4, "scale_x": -1.7, "scale_y": 0.7},
}
VIEW = Region(-0.45, -0.3, 0.45, 0.3, 270, 180)  # the middle of the canvas, 300 pixels to a unit


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 60, "height_px": 40}})
    s.new_history()
    return s


def place(over: dict) -> dict:
    return {"tx": 0.0, "ty": 0.0, "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0, **over}


def find(s, layer_id):
    return next(l for l in s.doc.layers if l.id == layer_id)


def add(s, kind: str, where: dict) -> str:
    """A layer to paint on, placed at `where`."""
    if kind == "pixels":
        layer = s.apply({"op": "add_pixels"})
    elif kind == "mask":
        layer = s.apply({"op": "add_cppn"})
    else:  # an image; "uneven": its pixels are twice as wide as high in the layer's own space
        layer = s.apply({"op": "add_image", "asset": s.ctx.assets.add_array(np.zeros((800, 800, 4), np.uint8))})
        if kind == "uneven":
            find(s, layer).frame = [-1.0, -0.5, 1.0, 0.5]
            s.new_history()
    s.apply({"op": "set_layer", "id": layer, "props": {"transform": place(where)}})
    return layer


def shown(s, layer_id, on: str) -> np.ndarray:
    """What is painted, (H, W) from 0 to 1: the pixels' alpha, or what the mask hides."""
    with torch.no_grad():
        if on == "mask":
            return 1 - render_mask(find(s, layer_id), s.doc.canvas, VIEW, s.ctx).cpu().numpy()
        return render_layer(find(s, layer_id), s.doc.canvas, VIEW, s.ctx)[..., 3].cpu().numpy()


def axes(cover: np.ndarray) -> tuple[float, float]:
    """The long and short diameter, in canvas units, of the disc or ellipse in `cover`."""
    ys, xs = np.mgrid[0 : cover.shape[0], 0 : cover.shape[1]]
    total = cover.sum()
    dx, dy = xs - (cover * xs).sum() / total, ys - (cover * ys).sum() / total
    spread = np.array([[(cover * dx * dx).sum(), (cover * dx * dy).sum()], [(cover * dx * dy).sum(), (cover * dy * dy).sum()]]) / total
    short, long = 4 * np.sqrt(np.linalg.eigvalsh(spread)) / 300
    return long, short


@pytest.mark.parametrize("tip", [None, {"shape": "round", "hardness": 1.0}], ids=["line", "tip"])
@pytest.mark.parametrize("kind", ["pixels", "image", "uneven", "mask"])
@pytest.mark.parametrize("where", list(PLACES))
def test_a_dab_is_round_and_its_size(session, where, kind, tip):
    layer, on = add(session, kind, PLACES[where]), "mask" if kind == "mask" else "layer"
    session.apply({"op": "paint", "id": layer, "on": on, "points": [[0.0, 0.0]], "size": 0.3, "erase": on == "mask", **({"tip": tip} if tip else {})})
    long, short = axes(shown(session, layer, on))
    assert long / short < 1.02 and math.isclose(long, 0.3, abs_tol=0.006)


@pytest.mark.parametrize("kind", ["pixels", "uneven", "mask"])
@pytest.mark.parametrize("where", ["home", "turned", "stretched, turned", "flipped, stretched"])
def test_a_soft_flat_tip_lies_as_the_cursor_shows_it(session, where, kind):
    stroke = {"op": "paint", "points": [[-0.15, -0.05], [0.1, 0.05]], "size": 0.2, "tip": {"hardness": 0.3, "roundness": 0.4, "angle": 30.0}}
    plain = add(session, "pixels", {})
    session.apply({**stroke, "id": plain, "on": "layer"})
    layer, on = add(session, kind, PLACES[where]), "mask" if kind == "mask" else "layer"
    session.apply({**stroke, "id": layer, "on": on, "erase": on == "mask"})
    assert np.abs(shown(session, layer, on) - shown(session, plain, "layer")).max() < 0.06


@pytest.mark.parametrize("kind", ["pixels", "uneven", "mask"])
@pytest.mark.parametrize("where", list(PLACES))
def test_a_selection_and_a_gradient_fill_keep_their_shape(session, where, kind):
    if kind == "uneven":
        layer = add(session, "uneven", PLACES[where])
        find(session, layer).kind = "pixels"  # an image is filled once it is a pixel layer
    else:
        layer = add(session, kind, PLACES[where])
    on = "mask" if kind == "mask" else "layer"
    disc = {"shape": "ellipse", "box": [-0.15, -0.15, 0.15, 0.15]}
    fades = {"kind": "radial", "from": [0.0, 0.0], "to": [0.15, 0.0], "stops": [[0, "#000000"], [1, "#ffffff" if on == "mask" else "#00000000"]]}
    session.apply({"op": "fill", "id": layer, "on": on, "gradient": fades, "selection": disc})
    long, short = axes(shown(session, layer, on))
    assert long / short < 1.02
