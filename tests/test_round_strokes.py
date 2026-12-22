"""A round brush is round on the canvas, whatever the placement of the layer or mask it paints:
moved, turned, stretched, flipped, or a raster whose own pixels are not square."""

import math

import numpy as np
import pytest
import torch

from cppn_studio.app.session import Session
from cppn_studio.assets import store
from cppn_studio.net.coords import Region
from cppn_studio.paint import brush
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


SIDE = 540  # pixels along a raster here, on a square canvas 2 units wide: finer than VIEW


@pytest.fixture(scope="module")
def shared(device, tmp_path_factory):
    """One session for every case: small rasters, whose PNGs (nothing here reads them) are not written.
    Two threads: with one per core, small work like this waits many times over on a busy machine."""
    threads = torch.get_num_threads()
    torch.set_num_threads(min(2, threads))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(brush, "PAINT_LONG_SIDE", SIDE)
        patch.setattr(store, "_write_png", lambda arr, path: None)
        folder = tmp_path_factory.mktemp("strokes")
        s = Session(device, folder / "work", folder / "home", seed=4)
        s.apply({"op": "set_canvas", "props": {"width_px": 40, "height_px": 40}})
        yield s
    torch.set_num_threads(threads)


@pytest.fixture
def session(shared):
    """The shared session with nothing in it: no layers, rasters or undo steps of the case before."""
    shared.doc.layers.clear()
    for asset in shared.ctx.assets.ids():
        shared.ctx.assets.remove(asset)
    shared.new_history()
    return shared


@pytest.fixture(scope="module")
def drawn():
    """What a stroke looks like on a pixel layer that lies straight, painted once per stroke."""
    seen = {}

    def look(s, stroke: dict) -> np.ndarray:
        if (key := repr(stroke)) not in seen:
            plain = add(s, "pixels", {})
            s.apply({**stroke, "id": plain, "on": "layer"})
            seen[key] = shown(s, plain, "layer")
        return seen[key]

    return look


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
        layer = s.apply({"op": "add_image", "asset": s.ctx.assets.add_array(np.zeros((SIDE, SIDE, 4), np.uint8))})
        if kind == "uneven":
            find(s, layer).frame = [-1.0, -0.5, 1.0, 0.5]
            s.new_history()
    s.apply({"op": "set_layer", "id": layer, "props": {"transform": place(where)}})
    return layer


def give_mask(s, layer_id, linked: bool, where: dict) -> None:
    """A white mask of its own, placed at `where`."""
    white = s.ctx.assets.add_array(np.full((SIDE, SIDE), 255, np.uint8))
    s.apply({"op": "set_mask", "id": layer_id, "mask": {"asset": white, "channel": "luma", "linked": linked, "fill": 1.0, "transform": place(where)}})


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
@pytest.mark.parametrize("kind", ["pixels", "image", "uneven", "mask", "stretched mask"])
@pytest.mark.parametrize("where", list(PLACES))
def test_a_dab_is_round_and_its_size(session, where, kind, tip):
    layer, on = add(session, kind.split()[-1], PLACES[where]), "mask" if "mask" in kind else "layer"
    if kind == "stretched mask":  # one that is there already, itself stretched
        give_mask(session, layer, True, {"scale_x": 1.5, "scale_y": 0.7})
    session.apply({"op": "paint", "id": layer, "on": on, "points": [[0.0, 0.0]], "size": 0.3, "erase": on == "mask", **({"tip": tip} if tip else {})})
    long, short = axes(shown(session, layer, on))
    assert long / short < 1.02 and math.isclose(long, 0.3, abs_tol=0.006)


@pytest.mark.parametrize("kind", ["pixels", "uneven", "mask"])
@pytest.mark.parametrize("where", ["home", "turned", "stretched, turned", "flipped, stretched"])
def test_a_soft_flat_tip_lies_as_the_cursor_shows_it(session, drawn, where, kind):
    stroke = {"op": "paint", "points": [[-0.15, -0.05], [0.1, 0.05]], "size": 0.2, "tip": {"hardness": 0.3, "roundness": 0.4, "angle": 30.0}}
    layer, on = add(session, kind, PLACES[where]), "mask" if kind == "mask" else "layer"
    session.apply({**stroke, "id": layer, "on": on, "erase": on == "mask"})
    assert np.abs(shown(session, layer, on) - drawn(session, stroke)).max() < 0.06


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


TEXTURED = {
    "chalk": {"shape": "chalk", "hardness": 0.6, "spacing": 0.06},
    "spatter": {"shape": "spatter", "hardness": 0.9, "spacing": 0.6, "scatter": 0.4},
    "scattered round": {"hardness": 0.5, "spacing": 0.5, "scatter": 0.8},
    "scattered flat": {"hardness": 0.8, "roundness": 0.3, "angle": 30.0, "spacing": 0.4, "scatter": 0.6},
}


def textured(tip: str, **more) -> dict:
    return {"op": "paint", "points": [[-0.1, -0.04], [0.1, 0.04]], "size": 0.3, "tip": TEXTURED[tip], "seed": 11, **more}


def off(a: np.ndarray, b: np.ndarray) -> float:
    """How much two strokes differ, as a share of the paint in `b`."""
    return float(np.abs(a - b).sum() / b.sum())


@pytest.mark.parametrize("tip", list(TEXTURED))
@pytest.mark.parametrize("kind", ["pixels", "image", "uneven", "mask new", "mask linked", "mask unlinked"])
@pytest.mark.parametrize("where", ["turned", "stretched, turned", "flipped", "flipped, stretched"])
def test_a_strokes_texture_lies_along_the_canvas(session, drawn, where, kind, tip):
    """The canvas shows a stroke stamped along its own axes: what is painted is the same, not the
    pattern turned or flipped with the layer. A layer that lies straight gives what was shown."""
    kind, _, link = kind.partition(" ")
    layer, on = add(session, kind, PLACES[where]), "mask" if kind == "mask" else "layer"
    if link in ("linked", "unlinked"):  # a mask that is there already, itself turned
        give_mask(session, layer, link == "linked", {"rotation": 0.6})
    session.apply(textured(tip, id=layer, on=on, erase=on == "mask"))
    # (0.6 to 2 when the pattern turned with the layer; what is left is the edge of each grain)
    assert off(shown(session, layer, on), drawn(session, textured(tip))) < (0.2 if kind == "uneven" else 0.12)


@pytest.mark.parametrize("tip", list(TEXTURED))
def test_erasing_a_textured_stroke_on_a_turned_layer_takes_it_away(session, tip):
    layer = add(session, "pixels", PLACES["turned"])
    alpha = lambda: session.ctx.assets.image(find(session, layer).asset)[..., 3] / 255.0  # noqa: E731
    session.apply(textured(tip, id=layer, on="layer"))
    painted = alpha()
    session.apply(textured(tip, id=layer, on="layer", erase=True))
    assert painted.max() == 1.0 and np.abs(alpha() - painted * (1 - painted)).max() < 0.01  # the eraser's pattern is the brush's


@pytest.mark.parametrize("where", list(PLACES))
def test_the_same_command_paints_the_same_pixels(session, where):
    pixels = []
    for _ in range(2):
        layer = add(session, "pixels", PLACES[where])
        session.apply(textured("spatter", id=layer, on="layer"))
        pixels.append(session.ctx.assets.image(find(session, layer).asset))
    assert np.array_equal(*pixels)
    session.undo()
    session.redo()
    assert np.array_equal(session.ctx.assets.image(find(session, layer).asset), pixels[1])
