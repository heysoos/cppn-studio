"""The marquee (a selection), Delete inside it, the brush kept inside it, and the Fill tool."""

import numpy as np
import pytest

from cppn_studio.app.session import CommandError, Session
from cppn_studio.paint.selection import bounds, coverage, parse_selection
from cppn_studio.document.model import Transform


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 40, "height_px": 40}})
    s.new_history()
    return s


def _pixel_layer(s):
    return s.apply({"op": "add_pixels"})


def _pixels(s, layer_id):
    layer = next(l for l in s.doc.layers if l.id == layer_id)
    return s.ctx.assets.image(layer.asset)


LEFT = {"shape": "rect", "box": [-1.0, -1.0, 0.0, 1.0]}  # the left half of a square canvas


def test_a_rectangle_covers_its_pixels_and_an_ellipse_less():
    rect = coverage(parse_selection(LEFT), 20, 20, 1.0, ())
    assert rect[:, :10].min() == 1.0 and rect[:, 10:].max() == 0.0
    oval = coverage(parse_selection({"shape": "ellipse", "box": [-1, -1, 1, 1]}), 20, 20, 1.0, ())
    assert oval[10, 10] == 1.0 and oval[0, 0] == 0.0 and 0.6 < oval.mean() < 0.9


def test_shapes_add_subtract_and_invert():
    # the left half, plus the top right quarter, less a band through the middle
    sel = parse_selection({**LEFT, "more": [
        {"shape": "rect", "box": [0.0, -1.0, 1.0, 0.0], "op": "add"},
        {"shape": "rect", "box": [-1.0, -0.2, 1.0, 0.2], "op": "subtract"},
    ]})
    cov = coverage(sel, 20, 20, 1.0, ())
    assert cov[2, 2] == 1.0 and cov[2, 17] == 1.0 and cov[17, 17] == 0.0 and cov[10, 2] == 0.0
    inv = coverage(parse_selection({**LEFT, "invert": True}), 20, 20, 1.0, ())
    assert inv[:, :10].max() == 0.0 and inv[:, 10:].min() == 1.0
    for bad in [{**LEFT, "more": [{"shape": "rect", "box": [0, 0, 1, 1], "op": "melt"}]}, {**LEFT, "more": "x"}]:
        with pytest.raises(ValueError):
            parse_selection(bad)


def test_bad_selections_are_refused(session):
    layer = _pixel_layer(session)
    for bad in [{"shape": "star", "box": [0, 0, 1, 1]}, {"shape": "rect", "box": [0, 0, 1]}, {"shape": "rect", "box": [0, 0, "x", 1]}]:
        with pytest.raises(CommandError):
            session.apply({"op": "clear", "id": layer, "on": "layer", "selection": bad})


def test_fill_paints_a_whole_layer_or_only_the_selection(session):
    layer = _pixel_layer(session)
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ff0000"})
    px = _pixels(session, layer)
    assert (px[..., 0] == 255).all() and (px[..., 3] == 255).all()
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#0000ff", "selection": LEFT})
    px = _pixels(session, layer)
    w = px.shape[1]
    assert px[5, 2].tolist() == [0, 0, 255, 255] and px[5, w - 3].tolist() == [255, 0, 0, 255]


def test_a_linear_gradient_runs_from_its_start_to_its_end(session):
    layer = _pixel_layer(session)
    gradient = {"kind": "linear", "from": [-1, 0], "to": [1, 0], "stops": [[0, "#000000"], [1, "#ffffff"]]}
    session.apply({"op": "fill", "id": layer, "on": "layer", "gradient": gradient})
    row = _pixels(session, layer)[10, :, 0].astype(int)
    assert row[0] < 10 and row[-1] > 245 and (np.diff(row) >= 0).all()


def test_a_gradient_passes_through_every_stop_in_position_order(session):
    layer = _pixel_layer(session)
    # given out of order: the engine sorts them, so the picture is the same as the UI's preview
    stops = [[1, "#0000ff"], [0, "#ff0000"], [0.5, "#00ff00"]]
    session.apply({"op": "fill", "id": layer, "on": "layer", "gradient": {"kind": "linear", "from": [-1, 0], "to": [1, 0], "stops": stops}})
    row = _pixels(session, layer)[10]
    w = row.shape[0]
    assert row[0, 0] > 240 and row[0, 2] < 15  # red at the start
    assert row[w // 2, 1] > 240 and row[w // 2, 0] < 15 and row[w // 2, 2] < 15  # green in the middle
    assert row[-1, 2] > 240 and row[-1, 0] < 15  # blue at the end


def test_a_radial_gradient_takes_stops_too(session):
    layer = _pixel_layer(session)
    stops = [[0, "#ffffff"], [0.5, "#808080"], [1, "#000000"]]
    session.apply({"op": "fill", "id": layer, "on": "layer", "gradient": {"kind": "radial", "from": [0, 0], "to": [1, 0], "stops": stops}})
    px = _pixels(session, layer)
    assert px[px.shape[0] // 2, px.shape[1] // 2, 0] > 240 and px[0, 0, 0] < 20


@pytest.mark.parametrize("stops", [[[0, "#000000"]], [[0, "#000000"]] * 17, [[0, "#000000"], [2, "#ffffff"]], [[0, "nope"], [1, "#ffffff"]]])
def test_a_gradient_with_bad_stops_is_refused(session, stops):
    layer = _pixel_layer(session)
    with pytest.raises(CommandError):
        session.apply({"op": "fill", "id": layer, "on": "layer", "gradient": {"kind": "linear", "from": [-1, 0], "to": [1, 0], "stops": stops}})


def test_delete_clears_the_selection_from_pixels(session):
    layer = _pixel_layer(session)
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ffffff"})
    session.apply({"op": "clear", "id": layer, "on": "layer", "selection": LEFT})
    px = _pixels(session, layer)
    assert px[5, 2, 3] == 0 and px[5, -3, 3] == 255


def test_delete_on_a_mask_hides_the_selection(session):
    cppn = session.doc.layers[0].id
    session.apply({"op": "clear", "id": cppn, "on": "mask", "selection": LEFT})
    mask = session.doc.layers[0].mask
    grey = session.ctx.assets.image(mask.asset)[..., 0]
    assert grey[5, 2] == 0 and grey[5, -3] == 255


def test_a_live_layer_has_no_pixels_to_fill_or_clear(session):
    cppn = session.doc.layers[0].id
    with pytest.raises(CommandError, match="Rasterize"):
        session.apply({"op": "fill", "id": cppn, "on": "layer", "colour": "#ffffff"})


def test_the_brush_stays_inside_the_selection(session):
    layer = _pixel_layer(session)
    session.apply({"op": "paint", "id": layer, "on": "layer", "points": [[-0.8, 0.0], [0.8, 0.0]], "size": 0.3, "colour": "#ffffff", "selection": LEFT})
    alpha = _pixels(session, layer)[..., 3]
    h, w = alpha.shape
    assert alpha[h // 2, w // 8] == 255 and alpha[h // 2, w - w // 8] == 0


def test_each_is_one_undo_step(session):
    layer = _pixel_layer(session)
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ffffff"})
    session.undo()
    assert _pixels(session, layer)[..., 3].max() == 0


@pytest.mark.parametrize("bad", [{**LEFT, "invert": "false"}, {**LEFT, "invert": 1}, {"shape": "rect", "box": [0, 0, True, 1]}, {"shape": "rect", "box": [0, 0, "0", 1]}])
def test_selections_take_only_booleans_and_numbers(bad):
    with pytest.raises(ValueError):
        parse_selection(bad)


def test_a_shape_with_a_matrix_is_placed_by_it():
    # the left half turned a quarter turn about the centre: the top half (y < 0)
    turned = parse_selection({**LEFT, "matrix": [0, 1, -1, 0, 0, 0]})
    cov = coverage(turned, 20, 20, 1.0, ())
    assert cov[:10].min() == 1.0 and cov[10:].max() == 0.0
    # moved right by half the canvas: the right half
    moved = coverage(parse_selection({**LEFT, "matrix": [1, 0, 0, 1, 1.0, 0]}), 20, 20, 1.0, ())
    assert moved[:, 10:].min() == 1.0 and moved[:, :10].max() == 0.0
    assert bounds(turned) == pytest.approx((-1.0, -1.0, 1.0, 0.0))


@pytest.mark.parametrize("bad", [[1, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0], [1, 0, 0, 1, 0, float("nan")], "m"])
def test_a_matrix_is_six_numbers_that_can_be_undone(bad):
    with pytest.raises(ValueError):
        parse_selection({**LEFT, "matrix": bad})


def test_delete_reaches_only_the_selection_however_small(session):
    # Delete samples only around the selection: the result is the same as sampling everywhere
    layer = _pixel_layer(session)
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ffffff"})
    sel = {"shape": "ellipse", "box": [-0.3, -0.2, 0.25, 0.4], "more": [{"shape": "rect", "box": [0.1, -0.5, 0.5, 0.0], "op": "add"}, {"shape": "rect", "box": [-0.1, -0.1, 0.0, 0.0], "op": "subtract"}]}
    before = _pixels(session, layer).copy()
    session.apply({"op": "clear", "id": layer, "on": "layer", "selection": sel})
    h, w = before.shape[:2]
    expected = np.round(before[..., 3].astype(np.float32) * (1 - coverage(parse_selection(sel), w, h, 1.0, ()))).astype(np.uint8)
    assert np.array_equal(_pixels(session, layer)[..., 3], expected)
    inverted = {**sel, "invert": True}
    session.undo()
    session.apply({"op": "clear", "id": layer, "on": "layer", "selection": inverted})
    expected = np.round(before[..., 3].astype(np.float32) * (1 - coverage(parse_selection(inverted), w, h, 1.0, ()))).astype(np.uint8)
    assert np.array_equal(_pixels(session, layer)[..., 3], expected)


def test_coverage_samples_the_outline_finely_and_matches_sampling_everywhere():
    from cppn_studio.paint.selection import SUB, _covered, doc_coords
    sel = parse_selection({"shape": "ellipse", "box": [-0.7, -0.5, 0.4, 0.6], "more": [{"shape": "rect", "box": [-0.2, -0.9, 0.9, 0.1], "op": "add"}, {"shape": "ellipse", "box": [-0.1, -0.3, 0.3, 0.2], "op": "subtract"}]})
    w, h = 97, 61
    xy = doc_coords(w, h, w / h, (), SUB)
    everywhere = _covered(sel, xy[..., 0], xy[..., 1]).float().reshape(h, SUB, w, SUB).mean(dim=(1, 3)).numpy()
    cov = coverage(sel, w, h, w / h, ())
    assert np.abs(cov - everywhere).max() <= 1 / SUB**2 + 1e-6  # at most one sample in a rare pixel
    assert np.abs(cov - everywhere).mean() < 1e-3
    assert 0 < cov.mean() < 1 and ((cov > 0) & (cov < 1)).any()  # soft at the edge


def test_coverage_on_a_moved_turned_raster_samples_only_around_the_selection(monkeypatch):
    # a pasted copy or a turned layer: Delete there was as slow as sampling the whole raster finely
    from cppn_studio.paint import selection as marquee
    from cppn_studio.paint.selection import SUB, _covered, doc_coords
    sel = parse_selection({"shape": "ellipse", "box": [-0.7, -0.5, 0.4, 0.6], "more": [{"shape": "rect", "box": [-0.2, -0.9, 0.9, 0.1], "op": "add"}, {"shape": "rect", "box": [-0.1, -0.3, 0.3, 0.2], "op": "subtract", "matrix": [0.8, 0.6, -0.6, 0.8, 0.05, 0.0]}]})
    w, h = 97, 61
    transforms = (Transform(tx=0.2, ty=-0.1, rotation=0.4, scale_x=1.3, scale_y=0.9), Transform(tx=-0.05, rotation=-0.2, scale=1.1))
    xy = doc_coords(w, h, w / h, transforms, SUB)
    everywhere = _covered(sel, xy[..., 0], xy[..., 1]).float().reshape(h, SUB, w, SUB).mean(dim=(1, 3)).numpy()
    for invert in (False, True):
        chosen = {**sel, "invert": True} if invert else sel
        want = 1 - everywhere if invert else everywhere
        calls = []
        monkeypatch.setattr(marquee, "doc_coords", lambda *a, **k: calls.append(a) or doc_coords(*a, **k))
        cov = coverage(chosen, w, h, w / h, transforms)
        assert not calls  # not every pixel sampled SUB x SUB times
        assert np.abs(cov - want).max() <= 1 / SUB**2 + 1e-5
        assert np.abs(cov - want).mean() < 1e-3
    # a squashed-flat layer still works (the old way)
    flat = coverage(sel, w, h, w / h, (Transform(scale_x=0.0),))
    assert flat.shape == (h, w)


def test_delete_on_a_moved_layer_keeps_it_where_it_is_and_its_pixels_off_the_canvas(session):
    # Delete used to redraw a moved layer onto the canvas grid first: its Position went back to 0
    # and whatever hung off the canvas was lost
    layer = _pixel_layer(session)
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ffffff"})
    moved = {"tx": 1.0, "ty": 0.0, "rotation": 0.0, "scale_x": 1.0, "scale_y": 1.0}  # half off the right edge
    session.apply({"op": "set_layer", "id": layer, "props": {"transform": moved}})
    before = _pixels(session, layer).copy()
    # the middle third of the canvas, up and down: on the layer, its left part
    session.apply({"op": "clear", "id": layer, "on": "layer", "selection": {"shape": "rect", "box": [-0.33, -1.0, 0.33, 1.0]}})
    got = next(l for l in session.doc.layers if l.id == layer)
    assert got.transform == Transform(tx=1.0)
    px = _pixels(session, layer)
    assert px.shape == before.shape
    w = px.shape[1]
    # layer x runs -1 to 1; on the canvas it is x + 1: the selection takes layer x -1 to -0.67
    assert px[5, 1, 3] == 0 and px[5, w // 8, 3] == 0
    assert px[5, w // 4, 3] == 255  # layer x -0.5: canvas x 0.5, not selected
    assert px[5, w - 2, 3] == 255  # off the canvas: still there
