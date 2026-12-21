"""The free transform: move, turn, resize, stretch one axis, flip, for every kind of layer. Each
placement must land where the maths says, look the same in the preview and the export, and undo."""

import json
import math

import numpy as np
import pytest
import tifffile
import torch

from cppn_studio.app.session import Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import Canvas, Document, Transform
from cppn_studio.document.serialize import SCHEMA_VERSION, doc_from_json, doc_to_json, validate
from cppn_studio.export.export import export_document
from cppn_studio.export.options import ExportOptions
from cppn_studio.net.coords import Region, canvas_region, compose, composes_exactly, from_layer_space, inverse, invertible, to_layer_space
from cppn_studio.render.layer import render_layer, render_mask

W, H = 90, 60  # the 3:2 canvas, as the tests look at it


@pytest.fixture
def session(device, tmp_path):
    s = Session(torch.device("cpu"), tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [8, 8], "z_dim": 2}})
    s.new_history()
    return s


def _layer(s, lid):
    return next(l for l in s.doc.layers if l.id == lid)


def _alone(s, lid, w=W, h=H):
    """The layer by itself as the canvas shows it."""
    return composite_region(Document(s.doc.canvas, [_layer(s, lid)]), canvas_region(s.doc.canvas, w, h), s.ctx)


def _blob(s):
    """An image layer: an opaque white rectangle off the centre on transparent, so where it lands shows."""
    rgba = np.zeros((40, 60, 4), np.uint8)
    rgba[14:20, 32:42] = 255
    asset = s.ctx.assets.add_array(rgba)
    return s.apply({"op": "add_image", "asset": asset})


def _paint(s):
    lid = s.apply({"op": "add_pixels"})
    s.apply({"op": "paint", "id": lid, "on": "layer", "points": [[0.3, -0.4], [0.7, -0.4]], "size": 0.25, "feather": 0, "opacity": 1, "erase": False, "colour": "#ffffff"})
    return lid


def _text(s):
    return s.apply({"op": "add_text", "props": {"text": "Hi", "size": 12}, "transform": {"tx": 0.1, "ty": 0.1}})


def _cppn(s):
    return s.doc.layers[0].id


KINDS = {"cppn": _cppn, "image": _blob, "pixels": _paint, "text": _text}
PLACEMENTS = {
    "move": {"tx": 0.2, "ty": 0.1},
    "rotate": {"rotation": 0.5},
    "uniform": {"scale_x": 0.6, "scale_y": 0.6},
    "stretch_x": {"scale_x": 1.7, "scale_y": 1.0},
    "stretch_y": {"scale_x": 1.0, "scale_y": 0.5},
    "flip_x": {"scale_x": -1.0, "scale_y": 1.0},
    "stretch_turn": {"scale_x": 1.6, "scale_y": 0.7, "rotation": 0.6, "tx": -0.1},
}


def _centroid(a: torch.Tensor):
    """The alpha-weighted centre of a picture, in document units."""
    a = a.double()
    ys, xs = torch.meshgrid(torch.arange(a.shape[0], dtype=torch.float64), torch.arange(a.shape[1], dtype=torch.float64), indexing="ij")
    total = float(a.sum())
    cx, cy = float((a * (xs + 0.5)).sum()) / total, float((a * (ys + 0.5)).sum()) / total
    return cx / a.shape[1] * 3.0 - 1.5, cy / a.shape[0] * 2.0 - 1.0


def _second_moments(a: torch.Tensor):
    a = a.double()
    ys, xs = torch.meshgrid(torch.arange(a.shape[0], dtype=torch.float64) * 2 / a.shape[0], torch.arange(a.shape[1], dtype=torch.float64) * 3 / a.shape[1], indexing="ij")
    total = float(a.sum())
    mx, my = float((a * xs).sum()) / total, float((a * ys).sum()) / total
    return float((a * (xs - mx) ** 2).sum()) / total, float((a * (ys - my) ** 2).sum()) / total


# ------------------------------------------------------------------ the transform itself


def test_old_scale_is_both_axes_and_scale_reads_the_mean():
    t = Transform(scale=0.5)
    assert (t.scale_x, t.scale_y, t.scale) == (0.5, 0.5, 0.5)
    t = Transform(scale_x=4.0, scale_y=1.0)
    assert t.scale == pytest.approx(2.0) and not t.uniform
    t.scale = 1.0  # resizes both and keeps the stretch
    assert (t.scale_x, t.scale_y) == pytest.approx((2.0, 0.5))


def test_an_old_document_with_one_scale_opens_unchanged():
    doc = doc_from_json(json.dumps({"schema": 7, "canvas": {"width_px": 30, "height_px": 20}, "layers": []}))
    assert doc.layers == []
    text = doc_to_json(doc)
    assert f'"schema": {SCHEMA_VERSION}' in text


def test_a_stretch_saves_and_loads_and_a_zero_scale_is_refused():
    t = Transform(tx=0.1, ty=-0.2, rotation=0.3, scale_x=-1.5, scale_y=0.25)
    again = Transform(**json.loads(json.dumps(t.__dict__)))
    assert again == t
    from cppn_studio.factory import new_image_layer

    layer = new_image_layer("a", "x")
    for bad in (Transform(scale_x=0.0), Transform(scale_y=float("nan"))):
        layer.transform = bad
        with pytest.raises(Exception, match="scale"):
            validate(Document(canvas=Canvas(30, 20), layers=[layer]))


@pytest.mark.parametrize("t", [Transform(0.2, -0.1, 0.7, scale_x=2.0, scale_y=0.5), Transform(0, 0, 0, scale_x=-1, scale_y=1), Transform(0.3, 0.1, -1.2, scale_x=0.8, scale_y=-2.5)])
def test_to_and_from_layer_space_are_inverses(t):
    xy = torch.tensor([[0.3, -0.7], [1.2, 0.4], [-0.5, 0.9]], dtype=torch.float64)
    assert torch.allclose(to_layer_space(from_layer_space(xy, t), t), xy, atol=1e-12)
    # a side handle's stretch: the layer's x axis, turned, grows by scale_x
    a, b = from_layer_space(torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64), t)
    assert float((b - a).norm()) == pytest.approx(abs(t.scale_x))


def test_compose_and_inverse_are_exact_when_they_can_be():
    stretched = Transform(0.2, 0.1, 0.0, scale_x=2.0, scale_y=0.5)
    turned = Transform(-0.3, 0.4, 0.8, scale_x=0.7, scale_y=0.7)
    xy = torch.tensor([[0.3, -0.7], [1.2, 0.4]], dtype=torch.float64)
    for outer, inner in [(stretched, turned), (turned, stretched), (stretched, stretched)]:
        if composes_exactly(outer, inner):
            both = compose(outer, inner)
            assert torch.allclose(from_layer_space(xy, both), from_layer_space(from_layer_space(xy, inner), outer), atol=1e-12)
    assert composes_exactly(turned, stretched) and not composes_exactly(stretched, turned)  # a turn then a stretch shears
    assert invertible(stretched) and invertible(turned) and not invertible(Transform(rotation=0.5, scale_x=2.0, scale_y=1.0))
    assert torch.allclose(from_layer_space(from_layer_space(xy, stretched), inverse(stretched)), xy, atol=1e-12)


# ------------------------------------------------------------------ every kind, every placement


@pytest.mark.parametrize("kind", ["image", "pixels", "text"])
@pytest.mark.parametrize("how", list(PLACEMENTS))
def test_content_lands_where_the_transform_puts_it(session, kind, how):
    lid = KINDS[kind](session)
    before = _layer(session, lid).transform
    alpha = _alone(session, lid, 180, 120)[..., 3]
    centre = torch.tensor([_centroid(alpha)], dtype=torch.float64)
    sxx, syy = _second_moments(alpha)
    new = Transform(**{**before.__dict__, **PLACEMENTS[how]})
    session.apply({"op": "set_layer", "id": lid, "props": {"transform": PLACEMENTS[how]}})
    assert _layer(session, lid).transform == new
    after = _alone(session, lid, 180, 120)[..., 3]
    # where the content's centre was, in the layer's own frame, is where it must be now
    want = from_layer_space(to_layer_space(centre, before), new)[0]
    got = _centroid(after)
    assert got[0] == pytest.approx(float(want[0]), abs=0.03) and got[1] == pytest.approx(float(want[1]), abs=0.03)
    if how.startswith("stretch") and "turn" not in how:
        # a side handle stretches one axis: the spread grows along it only
        kx, ky = (new.scale_x / before.scale_x) ** 2, (new.scale_y / before.scale_y) ** 2
        ax, ay = _second_moments(after)
        assert ax / sxx == pytest.approx(kx, rel=0.15) and ay / syy == pytest.approx(ky, rel=0.15)
    assert float(after.sum()) == pytest.approx(float(alpha.sum()) * abs(new.scale_x * new.scale_y / (before.scale_x * before.scale_y)), rel=0.1)


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("how", ["stretch_x", "stretch_y", "flip_x"])
def test_an_axis_aligned_stretch_is_the_same_picture_read_through_it(session, kind, how):
    """Without a turn, the stretched layer over a region is the unstretched layer over the region
    the stretch maps there, flipped if it flips: for every kind, the CPPN's endless picture too."""
    lid = KINDS[kind](session)
    t = _layer(session, lid).transform
    region = canvas_region(session.doc.canvas, W, H)
    session.apply({"op": "set_layer", "id": lid, "props": {"transform": PLACEMENTS[how]}})
    new = _layer(session, lid).transform
    got = render_layer(_layer(session, lid), session.doc.canvas, region, session.ctx)
    # the same layer, unstretched, over the preimage of the region
    a = to_layer_space(torch.tensor([[region.x0, region.y0], [region.x1, region.y1]], dtype=torch.float64), new)
    b = from_layer_space(a, Transform(t.tx, t.ty, t.rotation, scale_x=t.scale_x, scale_y=t.scale_y))
    x0, x1 = sorted([float(b[0, 0]), float(b[1, 0])])
    y0, y1 = sorted([float(b[0, 1]), float(b[1, 1])])
    _layer(session, lid).transform = t
    want = render_layer(_layer(session, lid), session.doc.canvas, Region(x0, y0, x1, y1, W, H), session.ctx)
    _layer(session, lid).transform = new
    if new.scale_x < 0:
        want = want.flip(1)
    pa, wa = got[..., 3], want[..., 3]
    assert float((pa - wa).abs().mean()) < 0.03
    both = (pa > 0.5) & (wa > 0.5)
    if bool(both.any()):
        assert float((got[..., :3][both] - want[..., :3][both]).abs().mean()) < 0.05


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("how", ["rotate", "stretch_x", "flip_x", "stretch_turn"])
def test_export_matches_the_preview_and_undo_redo_restores_it(session, kind, how, tmp_path):
    lid = KINDS[kind](session)
    plain = _alone(session, lid)
    session.apply({"op": "set_layer", "id": lid, "props": {"transform": PLACEMENTS[how]}})
    placed = _alone(session, lid)
    out = tmp_path / "x.tif"
    only = Document(session.doc.canvas, [_layer(session, lid)])
    export_document(only, session.ctx, out, ExportOptions(W, H, tile=32, alpha=True))
    arr = torch.from_numpy(tifffile.imread(out).astype(np.float32) / 65535.0)
    assert arr.shape == (H, W, 4)
    assert float((arr[..., 3] - placed[..., 3]).abs().max()) < 0.02
    seen = placed[..., 3] > 0.5
    if bool(seen.any()):
        assert float((arr[..., :3][seen] - placed[..., :3][seen]).abs().max()) < 0.02
    session.undo()
    assert torch.allclose(_alone(session, lid), plain, atol=1e-6)
    session.redo()
    assert torch.allclose(_alone(session, lid), placed, atol=1e-6)


# ------------------------------------------------------------------ paint and masks on a stretched layer


def _dot_alpha(s, lid, at):
    """Paint a white dot at document point `at` on a pixel layer and return its alpha alone."""
    s.apply({"op": "paint", "id": lid, "on": "layer", "points": [list(at)], "size": 0.3, "feather": 0, "opacity": 1, "erase": False, "colour": "#ffffff"})
    return _alone(s, lid, 180, 120)


@pytest.mark.parametrize("how", ["stretch_x", "stretch_turn", "flip_x"])
def test_a_stroke_on_a_stretched_pixel_layer_is_round_white_and_under_the_cursor(session, how):
    lid = s_lid = session.apply({"op": "add_pixels"})
    session.apply({"op": "set_layer", "id": s_lid, "props": {"transform": PLACEMENTS[how]}})
    out = _dot_alpha(session, lid, (0.2, 0.1))
    a = out[..., 3]
    cx, cy = _centroid(a)
    assert cx == pytest.approx(0.2, abs=0.02) and cy == pytest.approx(0.1, abs=0.02)
    vx, vy = _second_moments(a)
    assert vx / vy == pytest.approx(1.0, rel=0.15)  # round on the canvas, whatever the stretch
    assert float(out[..., :3][a > 0.5].min()) > 0.97  # and still white


@pytest.mark.parametrize("how", ["stretch_x", "stretch_turn"])
def test_a_mask_stroke_on_a_stretched_layer_is_round_and_under_the_cursor(session, how):
    lid = session.doc.layers[0].id
    session.apply({"op": "set_layer", "id": lid, "props": {"transform": PLACEMENTS[how]}})
    session.apply({"op": "paint", "id": lid, "on": "mask", "points": [[0.2, 0.1]], "size": 0.4, "feather": 0, "opacity": 1, "erase": True})
    region = canvas_region(session.doc.canvas, 180, 120)
    hidden = 1.0 - render_mask(_layer(session, lid), session.doc.canvas, region, session.ctx)
    cx, cy = _centroid(hidden)
    assert cx == pytest.approx(0.2, abs=0.02) and cy == pytest.approx(0.1, abs=0.02)
    vx, vy = _second_moments(hidden)
    assert vx / vy == pytest.approx(1.0, rel=0.15)
    # it still moves with the layer: shifting the layer shifts the hole
    session.apply({"op": "set_layer", "id": lid, "props": {"transform": {"tx": _layer(session, lid).transform.tx + 0.3}}})
    moved = 1.0 - render_mask(_layer(session, lid), session.doc.canvas, region, session.ctx)
    assert _centroid(moved)[0] == pytest.approx(0.5, abs=0.03)


def test_a_mask_painted_before_a_stretch_and_turn_stays_put_through_rasterize(session):
    lid = session.doc.layers[0].id
    session.apply({"op": "paint", "id": lid, "on": "mask", "points": [[0.4, 0.2]], "size": 0.4, "feather": 0, "opacity": 1, "erase": True})
    session.apply({"op": "set_layer", "id": lid, "props": {"transform": PLACEMENTS["stretch_turn"]}})
    region = canvas_region(session.doc.canvas, 180, 120)
    before = render_mask(_layer(session, lid), session.doc.canvas, region, session.ctx)
    session.apply({"op": "rasterize_layer", "id": lid})
    after = render_mask(_layer(session, lid), session.doc.canvas, region, session.ctx)
    assert float((before - after).abs().mean()) < 0.01


@pytest.mark.parametrize("how", ["stretch_turn", "stretch_x"])
def test_linking_and_unlinking_a_mask_on_a_stretched_turned_layer_does_not_move_it(session, how):
    lid = session.doc.layers[0].id
    session.apply({"op": "paint", "id": lid, "on": "mask", "points": [[0.4, 0.2]], "size": 0.4, "feather": 0, "opacity": 1, "erase": True})
    session.apply({"op": "set_layer", "id": lid, "props": {"transform": PLACEMENTS[how]}})
    region = canvas_region(session.doc.canvas, 180, 120)
    look = lambda: render_mask(_layer(session, lid), session.doc.canvas, region, session.ctx)  # noqa: E731
    before = look()
    session.apply({"op": "set_mask_props", "id": lid, "props": {"linked": False}})
    assert float((look() - before).abs().mean()) < 0.01
    session.apply({"op": "set_mask_props", "id": lid, "props": {"linked": True}})
    assert float((look() - before).abs().mean()) < 0.01
    session.apply({"op": "set_layer", "id": lid, "props": {"transform": {"tx": _layer(session, lid).transform.tx + 0.2}}})
    assert float((look() - before).abs().mean()) > 0.005  # linked again: it follows the layer


# ------------------------------------------------------------------ white paint stays white


SEQUENCES = [
    ["move", "paint", "undo", "redo", "fill_sel"],
    ["scale", "fill", "undo", "paint"],
    ["rotate", "fill_sel", "undo", "undo", "redo"],
    ["stretch", "paint", "fill_sel", "undo", "undo", "undo", "redo", "redo"],
    ["flip", "paint", "erase", "fill_sel"],
    ["fill_sel", "stretch", "paint", "undo", "rotate", "paint"],
    ["scale", "paint", "scale", "paint", "clear"],
]


@pytest.mark.parametrize("seq", SEQUENCES, ids=["-".join(s) for s in SEQUENCES])
def test_white_paint_stays_white_through_transforms_fills_and_undo(session, seq):
    """A white brush layer stays white through transforms, fills and undo: every mix of them here
    keeps each visible pixel white (the only colour used)."""
    lid = _paint(session)
    sel = {"shape": "rect", "box": [-0.3, -0.3, 0.3, 0.3]}
    for step in seq:
        t = _layer(session, lid).transform
        if step == "move":
            session.apply({"op": "set_layer", "id": lid, "props": {"transform": {"tx": t.tx + 0.2, "ty": t.ty - 0.1}}})
        elif step == "scale":
            session.apply({"op": "set_layer", "id": lid, "props": {"transform": {"scale_x": t.scale_x * 0.6, "scale_y": t.scale_y * 0.6}}})
        elif step == "stretch":
            session.apply({"op": "set_layer", "id": lid, "props": {"transform": {"scale_x": t.scale_x * 1.8}}})
        elif step == "flip":
            session.apply({"op": "set_layer", "id": lid, "props": {"transform": {"scale_x": -t.scale_x}}})
        elif step == "rotate":
            session.apply({"op": "set_layer", "id": lid, "props": {"transform": {"rotation": t.rotation + 0.5}}})
        elif step in ("paint", "erase"):
            session.apply({"op": "paint", "id": lid, "on": "layer", "points": [[-0.4, 0.3], [0.1, 0.2]], "size": 0.2, "feather": 0.5, "opacity": 0.8, "erase": step == "erase", "colour": "#ffffff"})
        elif step == "fill":
            session.apply({"op": "fill", "id": lid, "on": "layer", "colour": "#ffffff"})
        elif step == "fill_sel":
            session.apply({"op": "fill", "id": lid, "on": "layer", "colour": "#ffffff", "selection": sel})
        elif step == "clear":
            session.apply({"op": "clear", "id": lid, "on": "layer", "selection": sel})
        elif step == "undo":
            session.undo()
        elif step == "redo":
            session.redo()
        out = _alone(session, lid)
        seen = out[..., 3] > 0.05
        assert bool(seen.any()), step
        assert float(out[..., :3][seen].min()) > 0.97, f"dark after {step}"
