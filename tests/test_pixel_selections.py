"""Selections made of pixels: how a grey picture is read as a selection, Select pixels (Ctrl-click on a
layer's picture), and the strokes of Quick mask. Every tool then works as strongly as the selection."""

import io
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app import selecting
from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region, layer_rgba
from cppn_studio.document.model import Transform
from cppn_studio.document.serialize import NEWEST_SCHEMA, SCHEMA_VERSION, ProjectVersionError, doc_from_json, doc_to_json
from cppn_studio.net.coords import canvas_region
from cppn_studio.paint.selection import bounds, coverage, coverage_in, parse_selection

W, H = 60, 40  # aspect 1.5: x from -1.5 to 1.5, y from -1 to 1
A = W / H
RECT = {"shape": "rect", "box": [-0.75, -0.5, 0.45, 0.5]}  # pixels 15 to 39 across, 10 to 30 down


def _png(size=(8, 8), alpha=True):
    rng = np.random.default_rng(1)
    buf = io.BytesIO()
    arr = (rng.random((size[1], size[0], 4 if alpha else 3)) * 255).astype(np.uint8)
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [8, 8], "z_dim": 4}})
    s.apply({"op": "set_canvas", "props": {"width_px": W, "height_px": H}})
    s.new_history()
    return s


def _soft(s) -> tuple[dict, np.ndarray]:
    """A selection that covers the canvas with a ramp and some noise, and its values."""
    grey = np.tile(np.linspace(0, 255, W), (H, 1))
    grey[::3, ::5] = 40
    grey = grey.astype(np.uint8)
    return {"shape": "pixels", "asset": s.ctx.assets.add_array(grey), "box": [-A, -1.0, A, 1.0]}, grey / 255.0


def _held(s, selection=None, w=W, h=H, transforms=(), frame=None) -> np.ndarray:
    chosen = s.doc.selection if selection is None else parse_selection(selection)
    return np.zeros((h, w)) if chosen is None else coverage(chosen, w, h, A, transforms, s.device, frame, s.ctx.assets)


def _layer(s, i):
    return next(l for l in s.doc.layers if l.id == i)


def _alpha(s, i) -> np.ndarray:
    return layer_rgba(_layer(s, i), s.doc.canvas, canvas_region(s.doc.canvas), s.ctx, bake_opacity=False)[..., 3].detach().cpu().numpy()


# ------------------------------------------------------------------ reading a picture


def test_a_picture_on_the_rasters_own_pixels_comes_back_exactly(session):
    soft, values = _soft(session)
    assert np.abs(_held(session, soft) - values).max() < 1e-5
    # a part of it, as a stroke's window asks for it
    part = coverage_in(parse_selection(soft), W, H, A, (), (7, 5, 31, 22), session.device, assets=session.ctx.assets)
    assert np.abs(part - values[5:22, 7:31]).max() < 1e-5


def test_large_pictures_are_read_in_strips_without_a_seam(session, monkeypatch):
    soft, _ = _soft(session)
    turned = {**soft, "matrix": [0.8, 0.3, -0.3, 0.8, 0.1, 0.0], "more": [{"shape": "ellipse", "box": [-0.4, -0.6, 0.7, 0.8], "op": "subtract"}]}
    whole = _held(session, turned)
    monkeypatch.setattr("cppn_studio.paint.selection.SOFT_CHUNK", W * 7)
    assert np.abs(_held(session, turned) - whole).max() < 1e-5


def test_adding_takes_the_stronger_and_subtracting_what_is_left(session):
    soft, v = _soft(session)
    hard = _held(session, RECT)
    more = lambda op: {**soft, "more": [{**RECT, "op": op}]}  # noqa: E731
    assert np.abs(_held(session, more("add")) - np.maximum(v, hard)).max() < 1e-5
    assert np.abs(_held(session, more("subtract")) - v * (1 - hard)).max() < 1e-5
    assert np.abs(_held(session, {**more("subtract"), "invert": True}) - (1 - v * (1 - hard))).max() < 1e-5
    # the picture as the shape added or taken away
    assert np.abs(_held(session, {**RECT, "more": [{**soft, "op": "subtract"}]}) - hard * (1 - v)).max() < 1e-5


def test_shapes_beside_a_picture_have_the_edges_they_have_without_it(session):
    """A clear picture added changes nothing: the soft way of working gives the outlines of the hard one."""
    clear = {"shape": "pixels", "asset": session.ctx.assets.add_array(np.zeros((H, W), np.uint8)), "box": [-A, -1.0, A, 1.0], "op": "add"}
    for shape in ({"shape": "ellipse", "box": [-0.91, -0.63, 0.72, 0.88]}, {**RECT, "matrix": [0.9, 0.35, -0.35, 0.9, 0.05, 0.02], "more": [{"shape": "ellipse", "box": [-0.3, -0.3, 0.9, 0.4], "op": "subtract"}]}):
        plain = _held(session, shape)
        assert np.abs(_held(session, {**shape, "more": [*shape.get("more", []), clear]}) - plain).max() < 1e-5


@pytest.mark.parametrize("t", [Transform(tx=0.3, ty=-0.1), Transform(rotation=0.5, scale_x=1.3, scale_y=1.3), Transform(rotation=0.4, scale_x=-0.7, scale_y=1.6)])
def test_a_raster_under_a_transform_reads_the_picture_where_it_lies(session, t):
    # a smooth picture, so that reading it in one step or two is the same
    y, x = np.mgrid[0:H, 0:W]
    grey = (127 + 120 * np.sin(x / 9.0) * np.cos(y / 8.0)).astype(np.uint8)
    soft = {"shape": "pixels", "asset": session.ctx.assets.add_array(grey), "box": [-A, -1.0, A, 1.0]}
    from cppn_studio.paint.selection import doc_coords

    got = _held(session, soft, 90, 60, (t,))
    xy = doc_coords(90, 60, A, (t,)).numpy()
    px, py = (xy[..., 0] + A) / (2 * A) * W, (xy[..., 1] + 1) / 2 * H
    well = (px > 2) & (px < W - 2) & (py > 2) & (py < H - 2)
    want = (127 + 120 * np.sin((px - 0.5) / 9.0) * np.cos((py - 0.5) / 8.0)) / 255.0
    assert np.abs(got - want)[well].max() < 0.02
    assert got[(px < -1) | (px > W + 1) | (py < -1) | (py > H + 1)].max(initial=0.0) == 0.0


def test_a_coarser_raster_reads_the_average(session):
    checks = np.indices((H, W)).sum(axis=0) % 2 * 255
    soft = {"shape": "pixels", "asset": session.ctx.assets.add_array(checks.astype(np.uint8)), "box": [-A, -1.0, A, 1.0]}
    assert np.abs(_held(session, soft, W // 2, H // 2) - 0.5).max() < 0.01


def test_bad_pictures_are_refused(session):
    soft, _ = _soft(session)
    for bad in ({"shape": "pixels", "box": [0, 0, 1, 1]}, {**soft, "asset": 7}, {**soft, "asset": "0" * 16}, {**soft, "box": [0, 0, 0, 1]}):
        with pytest.raises(CommandError):
            session.apply({"op": "set_selection", "selection": bad})
    assert session.doc.selection is None


# --------------------------------------------------------- the tools at the selection's strength


def _white(s) -> str:
    layer = s.apply({"op": "add_pixels"})
    s.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ffffff"})
    return layer


def _raster(s, layer) -> np.ndarray:
    return s.ctx.assets.image(_layer(s, layer).asset).astype(np.float32) / 255.0


def test_fill_brush_eraser_and_delete_take_the_selections_strength(session):
    soft, _ = _soft(session)
    layer = _white(session)  # (its raster has grown to the canvas's edges)
    h, w = _raster(session, layer).shape[:2]
    v = _held(session, soft, w, h, frame=_layer(session, layer).frame)
    session.apply({"op": "clear", "id": layer, "on": "layer", "selection": {"shape": "rect", "box": [-9, -9, 9, 9]}})
    stroke = {"points": [[-A, 0.0], [A, 0.0]], "size": 1.0, "opacity": 1.0, "tip": {"hardness": 1.0}, "colour": "#ffffff"}
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ffffff", "selection": soft})
    edge = slice(70, h - 70)  # (past the canvas the raster is clear)
    assert np.abs(_raster(session, layer)[edge, :, 3] - v[edge]).max() < 0.003
    session.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#ffffff"})
    session.apply({"op": "clear", "id": layer, "on": "layer", "selection": soft})
    assert np.abs(_raster(session, layer)[edge, :, 3] - (1 - v[edge])).max() < 0.004
    session.undo()
    session.apply({"op": "paint", "id": layer, "on": "layer", "erase": True, "selection": soft, **stroke})
    middle = slice(h // 2 - 100, h // 2 + 100)
    assert np.abs(_raster(session, layer)[middle, :, 3] - (1 - v[middle])).max() < 0.004
    clear = _white(session)
    session.apply({"op": "clear", "id": clear, "on": "layer", "selection": {"shape": "rect", "box": [-9, -9, 9, 9]}})
    session.apply({"op": "paint", "id": clear, "on": "layer", "selection": soft, **stroke})
    assert np.abs(_raster(session, clear)[middle, :, 3] - v[middle]).max() < 0.004
    session.apply({"op": "fill", "id": layer, "on": "mask", "colour": "#000000", "selection": soft})
    mask = session.ctx.assets.image(_layer(session, layer).mask.asset)[..., 0] / 255.0
    assert np.abs(mask - (1 - _held(session, soft, mask.shape[1], mask.shape[0]))).max() < 0.004


def test_a_gradient_fades_with_the_selection_too(session):
    soft, _ = _soft(session)
    layer, plain = _white(session), None
    for selection in (None, soft):
        session.apply({"op": "clear", "id": layer, "on": "layer", "selection": {"shape": "rect", "box": [-9, -9, 9, 9]}})
        gradient = {"kind": "linear", "from": [-A, 0], "to": [A, 0], "stops": [[0, "#ffffff"], [1, "#ffffff40"]]}
        session.apply({"op": "fill", "id": layer, "on": "layer", "gradient": gradient, **({"selection": selection} if selection else {})})
        got = _raster(session, layer)[..., 3]
        plain = got if plain is None else plain
    v = _held(session, soft, got.shape[1], got.shape[0], frame=_layer(session, layer).frame)
    assert np.abs(got - plain * v)[70:-70].max() < 0.006


def test_copy_cut_and_copy_merged_have_the_selections_soft_edge(session):
    soft, v = _soft(session)
    layer = _white(session)
    for merged in (False, True):
        session.copy_pixels(layer, soft, merged=merged)
        pasted = session.apply({"op": "paste_layers"})
        assert np.abs(_alpha(session, pasted) - v)[:-1].max() < 0.02  # (the white layer's own last row is not full at this size)
        session.undo()


# ------------------------------------------------------------------ Select pixels


def _make(s, kind) -> str:
    if kind == "network":
        return s.doc.layers[0].id
    if kind == "network with alpha":
        s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"alpha": True}})
        return s.doc.layers[0].id
    if kind == "image":
        layer = s.apply({"op": "add_image", "asset": s.import_asset(_png(), "i.png")["id"]})
        s.apply({"op": "set_layer", "id": layer, "props": {"transform": {"tx": 0.2, "rotation": 0.4, "scale_x": -0.8, "scale_y": 0.6}}})
        return layer
    if kind == "pixels":
        layer = s.apply({"op": "add_pixels"})
        s.apply({"op": "paint", "id": layer, "on": "layer", "points": [[-1.0, -0.4], [0.8, 0.5]], "size": 0.5, "opacity": 0.8, "tip": {"hardness": 0.2}})
        return layer
    return s.apply({"op": "add_text", "props": {"text": "Hi", "size": 5.0}})


@pytest.mark.parametrize("kind", ["network", "network with alpha", "image", "pixels", "text"])
@pytest.mark.parametrize("how", ["plain", "masked", "effects", "hidden", "faint", "clipped"])
def test_selects_what_every_kind_of_layer_shows(session, kind, how):
    layer = _make(session, kind)
    if how == "masked":
        soft, _ = _soft(session)
        session.apply({"op": "set_mask", "id": layer, "mask": {"asset": soft["asset"], "channel": "luma"}})
    if how == "effects":
        session.apply({"op": "add_effect", "id": layer, "kind": "blur", "params": {"radius": 0.05}})
    if how == "hidden":
        session.apply({"op": "set_layer", "id": layer, "props": {"visible": False}})
    if how == "faint":
        session.apply({"op": "set_layer", "id": layer, "props": {"opacity": 0.2}})
    if how == "clipped":
        session.apply({"op": "add_pixels"})
        session.apply({"op": "move_layer", "id": layer, "index": 1})
        session.apply({"op": "set_layer", "id": layer, "props": {"clip": True}})
    want = _alpha(session, layer)
    session.apply({"op": "select_pixels", "id": layer})
    assert want.max() > 0.3
    assert np.abs(_held(session) - want).max() <= 0.5 / 255 + 1e-5
    assert session.state()["undo"]["undoLabel"] == "Select pixels"
    session.undo()
    assert session.doc.selection is None


def test_a_layer_that_covers_the_canvas_selects_all_of_it_and_is_not_drawn(session, monkeypatch):
    monkeypatch.setattr(selecting, "layer_rgba", None)
    session.apply({"op": "select_pixels", "id": session.doc.layers[0].id})
    assert session.doc.selection == {"shape": "rect", "box": [-A, -1.0, A, 1.0]}


def test_a_layer_that_shows_nothing_leaves_the_selection_and_says_so(session):
    session.apply({"op": "set_selection", "selection": RECT})
    layer = session.apply({"op": "add_pixels"})
    steps = len(session.steps())
    for mode in selecting.MODES:
        session.notes.clear()
        session.apply({"op": "select_pixels", "id": layer, "mode": mode})
        assert session.doc.selection == RECT and len(session.steps()) == steps
        assert "nothing to select" in session.notes[0]


def test_modes_add_subtract_and_intersect(session):
    layer = _make(session, "pixels")
    a, b = _held(session, RECT), _alpha(session, layer)
    for mode, want in (("add", np.maximum(a, b)), ("subtract", a * (1 - b)), ("intersect", np.minimum(a, b)), ("new", b)):
        session.apply({"op": "set_selection", "selection": RECT})
        session.apply({"op": "select_pixels", "id": layer, "mode": mode})
        assert np.abs(_held(session) - want).max() < 0.006, mode
    session.apply({"op": "set_selection", "selection": None})
    session.apply({"op": "select_pixels", "id": layer, "mode": "subtract"})  # nothing to take from: a new one
    assert np.abs(_held(session) - b).max() < 0.003


def test_nothing_left_deselects_and_a_weak_selection_says_it_has_no_outline(session):
    layer = _white(session)
    session.apply({"op": "set_selection", "selection": RECT})
    session.apply({"op": "select_pixels", "id": layer, "mode": "subtract"})
    assert session.doc.selection is None and session.notes == ["Nothing is selected now."]
    faint = session.apply({"op": "add_pixels"})
    session.apply({"op": "fill", "id": faint, "on": "layer", "colour": "#ffffff", "opacity": 0.4, "selection": RECT})
    session.notes.clear()
    session.apply({"op": "select_pixels", "id": faint})
    assert session.notes == [selecting.WEAK]


def test_selects_a_mask(session):
    layer = session.doc.layers[0].id
    with pytest.raises(CommandError, match="no mask"):
        session.apply({"op": "select_pixels", "id": layer, "on": "mask"})
    session.apply({"op": "fill", "id": layer, "on": "mask", "colour": "#000000", "selection": RECT})
    session.apply({"op": "set_mask_props", "id": layer, "props": {"invert": True}})
    session.apply({"op": "select_pixels", "id": layer, "on": "mask"})
    held = _held(session)
    assert held[11:29, 16:38].min() > 0.99 and held[:9].max() < 0.01 and held[:, 41:].max() < 0.01


def test_a_selection_is_a_snapshot(session):
    text = _make(session, "text")
    session.apply({"op": "select_pixels", "id": text})
    before = _held(session)
    session.apply({"op": "set_text", "id": text, "props": {"text": "Other"}})
    assert np.array_equal(_held(session), before)


def test_the_letters_are_cut_out(session):
    """The owner's example: select the text, invert, a new pixel layer, fill, hide the text."""
    session.apply({"op": "set_canvas", "props": {"width_px": 2048, "height_px": 1365}})
    text = session.apply({"op": "add_text", "props": {"text": "Hi", "size": 150.0}})
    letters = _alpha(session, text)
    assert letters.max() == 1.0 and letters.mean() < 0.5
    session.apply({"op": "select_pixels", "id": text})
    chosen = {**session.doc.selection, "invert": True}
    session.apply({"op": "set_selection", "selection": chosen})
    sheet = session.apply({"op": "add_pixels", "above": text})
    session.apply({"op": "fill", "id": sheet, "on": "layer", "colour": "#000000", "selection": chosen})
    session.apply({"op": "set_layer", "id": text, "props": {"visible": False}})
    assert np.abs(_alpha(session, sheet) - (1 - letters)).max() < 0.03
    seen = composite_region(session.doc, canvas_region(session.doc.canvas), session.ctx)[..., :3].detach().cpu().numpy()
    assert seen[letters < 0.01].max() < 0.03


# ------------------------------------------------------------------ Quick mask's strokes

STROKE = {"op": "paint", "on": "selection", "points": [[-0.9, 0.1], [0.7, -0.3]], "size": 0.4, "opacity": 1.0, "tip": {"hardness": 0.3}, "erase": False}


def _stroke_cover(s, opacity=1.0, **over) -> np.ndarray:
    """The same stroke as a white one on black: what the selection should gain."""
    from cppn_studio.paint import brush, tips

    c = {**STROKE, **over}
    px = [((x + A) / (2 * A) * W, (y + 1) / 2 * H) for x, y in c["points"]]
    grey = brush.paint_grey(np.zeros((H, W), np.uint8), px, c["size"] / 2 * H / 2, 0.0, opacity, 1.0, "cpu", tips.tip_from_json(c["tip"]))
    return grey / 255.0


def test_a_stroke_adds_to_the_selection_and_another_takes_away(session):
    cover = _stroke_cover(session)
    session.apply(STROKE)
    assert np.abs(_held(session) - cover).max() < 0.005
    assert session.state()["undo"]["undoLabel"] == "Add to selection"
    session.apply({**STROKE, "erase": True, "opacity": 0.5})
    assert np.abs(_held(session) - cover * (1 - 0.5 * cover)).max() < 0.01
    assert session.state()["undo"]["undoLabel"] == "Subtract from selection"
    session.undo()
    assert np.abs(_held(session) - cover).max() < 0.005
    session.undo()
    assert session.doc.selection is None


def test_strokes_build_on_shapes_inverted_and_turned_selections(session):
    cover = _stroke_cover(session)
    for chosen in (RECT, {**RECT, "invert": True}, {**RECT, "matrix": [0.8, 0.5, -0.5, 0.8, 0.0, 0.1]}, {"shape": "rect", "box": [-9, -9, 9, 9]}):
        session.apply({"op": "set_selection", "selection": chosen})
        a = _held(session)
        session.apply(STROKE)
        assert np.abs(_held(session) - (a + (1 - a) * cover)).max() < 0.01
        session.apply({"op": "set_selection", "selection": chosen})
        session.apply({**STROKE, "erase": True})
        assert np.abs(_held(session) - a * (1 - cover)).max() < 0.01


def test_strokes_that_change_nothing_leave_no_step(session):
    steps = len(session.steps())
    session.apply({**STROKE, "erase": True})  # nothing to take from
    session.apply({**STROKE, "points": [[5.0, 5.0]]})  # beside the canvas
    session.apply({**STROKE, "opacity": 0.0})
    assert len(session.steps()) == steps and session.doc.selection is None
    session.apply({"op": "set_selection", "selection": RECT})
    session.apply({**STROKE, "erase": True, "points": [[0.0, 0.0]], "size": 9.0, "tip": {"hardness": 1.0}})
    assert session.doc.selection is None  # painted all away: nothing is selected


def test_a_stroke_over_the_canvass_edge_reaches_it(session):
    session.apply({**STROKE, "points": [[-A, -1.0], [-A, 1.0]], "tip": {"hardness": 1.0}})
    held = _held(session)
    assert held[:, 0].min() == 1.0 and held[:, 20:].max() == 0.0
    # painted to the edge and then magnified, it is as strong there
    assert _held(session, w=W * 8, h=H * 8)[:, 0].min() > 0.99


def test_the_picture_is_only_as_large_as_what_is_selected_and_gone_when_no_step_has_it(session, monkeypatch):
    session.apply({**STROKE, "points": [[0.0, 0.0]], "size": 0.2})
    assert session.ctx.assets.size(session.doc.selection["asset"])[0] < 12
    monkeypatch.setattr("cppn_studio.app.session.UNDO_DEPTH", 20)
    for i in range(80):
        session.apply({**STROKE, "points": [[-1.2 + i * 0.03, 0.3 * math.sin(i)]], "size": 0.1})
    store, made = session._selection_pictures
    for job in list(store._writing.values()):  # one still being written stays in memory until the next is made
        job.result()
    session.apply({**STROKE, "points": [[0.0, 0.0]], "size": 0.1})
    assert len(made) <= 20 + selecting.SWEEP_EVERY + 1
    assert len([p for p in store.root.iterdir() if p.suffix == ".png"]) <= len(store.ids()) + 1
    assert len({k[0] for k in store._images if k[0] in made}) <= selecting.IN_MEMORY + 1
    while session.undo():  # every step there is still has its picture
        _held(session)
    while session.redo():
        _held(session)


# ------------------------------------------------------------------ files


def test_only_a_file_with_a_picture_needs_the_newer_schema(session, tmp_path):
    session.apply({"op": "set_selection", "selection": RECT})
    assert json.loads(doc_to_json(session.doc))["schema"] == SCHEMA_VERSION
    session.apply(STROKE)
    text = doc_to_json(session.doc)
    assert json.loads(text)["schema"] == 11 and doc_from_json(text) == session.doc
    with pytest.raises(ProjectVersionError):
        doc_from_json(text.replace('"schema": 11', f'"schema": {NEWEST_SCHEMA + 1}'))


def test_saved_and_opened_with_its_picture(session, tmp_path):
    session.apply(STROKE)
    before, asset = _held(session), session.doc.selection["asset"]
    session.save(tmp_path / "a.cppn")
    session.open(tmp_path / "a.cppn")
    assert np.array_equal(_held(session), before)
    session.apply({**STROKE, "erase": True, "opacity": 0.5})  # and it can be painted on
    # a file that has lost the picture opens without the selection
    import zipfile

    with zipfile.ZipFile(tmp_path / "a.cppn") as old, zipfile.ZipFile(tmp_path / "b.cppn", "w") as new:
        for name in old.namelist():
            if asset not in name:
                new.writestr(name, old.read(name))
    session.open(tmp_path / "b.cppn")
    assert session.doc.selection is None and session.doc.layers


def test_two_pictures_in_a_selection_become_one(session):
    soft, v = _soft(session)
    other = {**soft, "asset": session.ctx.assets.add_array((255 - v * 255).round().astype(np.uint8)), "op": "add"}
    session.apply({"op": "set_selection", "selection": {**soft, "more": [other]}})
    assert "more" not in session.doc.selection
    assert np.abs(_held(session) - np.maximum(v, 1 - v)).max() < 0.005


def test_a_very_large_canvas_has_its_selections_drawn_coarser(session, monkeypatch):
    monkeypatch.setattr(selecting, "MAX_PIXELS", W * H // 4)
    session.apply(STROKE)
    assert session.ctx.assets.size(session.doc.selection["asset"])[0] <= W // 2
    assert np.abs(_held(session) - _stroke_cover(session)).max() < 0.35


def test_a_moved_selection_can_be_painted_on(session):
    session.apply(STROKE)
    box = session.doc.selection["box"]
    session.apply({"op": "set_selection", "selection": {**session.doc.selection, "box": [box[0] + 0.013, box[1], box[2] + 0.013, box[3]]}})
    a = _held(session)
    session.apply({**STROKE, "erase": True, "opacity": 0.5})
    assert np.abs(_held(session) - a * (1 - 0.5 * _stroke_cover(session))).max() < 0.02


def test_a_picture_an_open_window_may_bring_back_is_kept_until_it_no_longer_may(session, monkeypatch):
    monkeypatch.setattr("cppn_studio.app.session.UNDO_DEPTH", 5)
    session.apply({**STROKE, "points": [[0.0, 0.0]], "size": 0.2})
    first = session.doc.selection
    many = [{**STROKE, "points": [[-1.2 + i * 0.03, 0.4]], "size": 0.1} for i in range(40)]
    session.remembered["a window"] = {first["asset"]}
    for cmd in many:
        session.apply(cmd)
    assert first["asset"] in session.ctx.assets.ids()
    session.apply({"op": "set_selection", "selection": first})  # Esc in Quick mask, Reselect, a paste
    assert _held(session).max() > 0.9
    session.remembered.clear()
    for cmd in many:
        session.apply({**cmd, "erase": True})
        session.apply({**cmd, "size": 0.15})
    assert first["asset"] not in session.ctx.assets.ids()
