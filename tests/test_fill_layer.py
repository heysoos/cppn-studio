"""How a fill layer draws. Fill layers are no longer made (the Fill tool fills pixels instead), but
an older project's are drawn once, as it opens, to become layers of pixels."""

import math

import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import Canvas, Document, ImageLayer
from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, referenced_assets, validate
from cppn_studio.factory import new_fill_layer
from cppn_studio.net.coords import canvas_region
from cppn_studio.render.layer import render_layer
from cppn_studio.render.progressive import render_progressive

WIDE = Canvas(300, 200)
SQUARE = Canvas(100, 100)


def _px(out, x, y):
    return out[y, x].tolist()


def test_a_solid_fill_covers_the_canvas_with_its_colour(ctx):
    layer = new_fill_layer("fill", color="#ff8000")
    out = render_layer(layer, WIDE, canvas_region(WIDE), ctx)
    assert out.shape == (200, 300, 4)
    for x, y in ((0, 0), (299, 199), (150, 100)):
        assert _px(out, x, y) == pytest.approx([1, 128 / 255, 0, 1], abs=1e-4)


def test_a_solid_fill_can_be_partly_transparent(ctx):
    layer = new_fill_layer("fill", color="#ff000080")
    out = render_layer(layer, SQUARE, canvas_region(SQUARE), ctx)
    assert _px(out, 50, 50) == pytest.approx([1, 0, 0, 128 / 255], abs=1e-4)


def test_a_linear_fill_runs_across_the_canvas_from_left_to_right(ctx):
    layer = new_fill_layer("fill", fill="linear", stops=[[0.0, "#000000"], [1.0, "#ffffff"]])
    out = render_layer(layer, WIDE, canvas_region(WIDE), ctx)
    assert _px(out, 0, 100)[0] == pytest.approx(0.0, abs=0.01)
    assert _px(out, 150, 100)[0] == pytest.approx(0.5, abs=0.01)
    assert _px(out, 299, 100)[0] == pytest.approx(1.0, abs=0.01)
    assert _px(out, 150, 0) == pytest.approx(_px(out, 150, 199))  # the same all the way down
    assert _px(out, 150, 100)[3] == 1.0


def test_a_linear_fill_turns_with_its_layer(ctx):
    layer = new_fill_layer("fill", fill="linear", stops=[[0.0, "#000000"], [1.0, "#ffffff"]])
    layer.transform.rotation = math.pi / 2
    out = render_layer(layer, SQUARE, canvas_region(SQUARE), ctx)
    across = abs(_px(out, 5, 50)[0] - _px(out, 95, 50)[0])
    down = abs(_px(out, 50, 5)[0] - _px(out, 50, 95)[0])
    assert across < 0.02 and down > 0.8


def test_a_radial_fill_spreads_from_the_layers_centre(ctx):
    layer = new_fill_layer("fill", fill="radial", stops=[[0.0, "#ffffff"], [1.0, "#000000"]])
    out = render_layer(layer, SQUARE, canvas_region(SQUARE), ctx)
    assert _px(out, 50, 50)[0] > 0.97
    assert _px(out, 75, 50)[0] == pytest.approx(0.5, abs=0.02)
    assert _px(out, 50, 0)[0] < 0.03 and _px(out, 0, 50)[0] < 0.03
    assert _px(out, 0, 0)[0] == 0.0  # past the last colour it stays that colour

    layer.transform.tx = 0.5
    moved = render_layer(layer, SQUARE, canvas_region(SQUARE), ctx)
    assert _px(moved, 75, 50)[0] > 0.97


def test_a_gradient_fades_to_transparent_without_darkening(ctx):
    layer = new_fill_layer("fill", fill="linear", stops=[[0.0, "#ff0000"], [1.0, "#00000000"]])
    out = render_layer(layer, SQUARE, canvas_region(SQUARE), ctx)
    r, g, b, a = _px(out, 50, 50)
    assert a == pytest.approx(0.5, abs=0.02)
    assert r > 0.97 and g < 0.01 and b < 0.01  # still red, only more see-through


def test_a_fill_layer_is_drawn_in_one_pass(ctx):
    layer = new_fill_layer("fill", fill="radial")
    passes = list(render_progressive(layer, WIDE, canvas_region(WIDE), ctx, pixels_per_sec=10.0))
    assert len(passes) == 1 and passes[0].shape == (200, 300, 4)


def test_a_fill_layer_survives_saving_as_text():
    layer = new_fill_layer("fill", fill="linear", color="#102030", stops=[[0.0, "#ff0000"], [0.4, "#00ff0080"], [1.0, "#0000ff"]])
    doc = Document(canvas=Canvas(64, 64), layers=[layer])
    validate(doc)
    back = doc_from_json(doc_to_json(doc))
    assert back.layers[0].kind == "fill"
    assert doc_to_json(back) == doc_to_json(doc)
    assert referenced_assets(back) == set()


@pytest.mark.parametrize(
    "fields",
    [
        {"fill": "conic"},
        {"color": "red"},
        {"color": "#12345"},
        {"fill": "linear", "stops": [[0.0, "#000000"]]},
        {"fill": "linear", "stops": [[0.0, "#000000"], [1.5, "#ffffff"]]},
        {"fill": "linear", "stops": [[0.0, "#000000"], [1.0, "white"]]},
    ],
)
def test_a_fill_that_makes_no_sense_is_refused(fields):
    doc = Document(canvas=Canvas(64, 64), layers=[new_fill_layer("fill", **fields)])
    with pytest.raises(DocumentError):
        validate(doc)


# ---- an old project's fill layers become layers of pixels as it opens ----


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 60, "height_px": 40}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [8], "z_dim": 2}})
    s.new_history()
    return s


def _image(s):
    rgba = composite_region(s.doc, canvas_region(s.doc.canvas, 60, 40), s.ctx)
    return torch.cat([rgba[..., :3] * rgba[..., 3:], rgba[..., 3:]], dim=-1)


def test_fill_layers_in_an_old_project_open_as_layers_of_pixels_that_look_the_same(session, tmp_path):
    fill = new_fill_layer("Sky", fill="linear", stops=[[0.0, "#ff0000"], [1.0, "#0000ff80"]])
    fill.opacity, fill.blend = 0.6, "multiply"
    session.doc.layers.append(fill)
    before = _image(session)
    path = tmp_path / "old.cppn"
    session.save(path)

    other = Session(session.device, tmp_path / "work2", tmp_path / "home2", seed=1)
    other.open(path)
    layer = other.doc.layers[-1]
    assert isinstance(layer, ImageLayer) and layer.kind == "pixels"
    assert (layer.id, layer.name, layer.opacity, layer.blend) == (fill.id, "Sky", 0.6, "multiply")
    assert torch.allclose(_image(other), before, atol=0.03)
    assert not other._undo  # opening is not an edit


@pytest.mark.parametrize("cmd", [{"op": "add_fill"}, {"op": "set_fill", "id": "x", "props": {}}])
def test_fill_layers_can_no_longer_be_made_or_changed(session, cmd):
    with pytest.raises(CommandError):
        session.apply(cmd)
