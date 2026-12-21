"""The marquee with every kind of layer: copy, cut, paste, Delete and fill inside a selection.

Copying with a selection copies the pixels of the layer as it looks (its effects and mask, at the
canvas's resolution); pasting adds them as a new layer of pixels, above the selected layer, where
they were. A layer with no pixels of its own (a CPPN, text, an imported image) is emptied inside a
selection through its mask, so it stays live.
"""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region, layer_rgba
from cppn_studio.document.model import ImageLayer
from cppn_studio.net.coords import canvas_region

W, H = 60, 40  # aspect 1.5: x from -1.5 to 1.5, y from -1 to 1
# lies on pixel edges: x 15..39, y 10..30
BOX = {"shape": "rect", "box": [-0.75, -0.5, 0.45, 0.5]}
KINDS = ["cppn", "image", "pixels", "text"]


def _png(colour=(200, 30, 30), size=(8, 8)):
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8], "z_dim": 4}})
    s.apply({"op": "set_canvas", "props": {"width_px": W, "height_px": H}})
    s.new_history()
    return s


def _make(s, kind) -> str:
    if kind == "cppn":
        return s.doc.layers[0].id
    if kind == "image":
        asset = s.import_asset(_png(), "red.png")["id"]
        layer = s.apply({"op": "add_image", "asset": asset})
        s.apply({"op": "set_layer", "id": layer, "props": {"transform": {"tx": 0.1, "ty": 0.05, "rotation": 0.0, "scale": 1.2}}})
        return layer
    if kind == "pixels":
        layer = s.apply({"op": "add_pixels"})
        s.apply({"op": "fill", "id": layer, "on": "layer", "colour": "#20c040"})
        s.apply({"op": "paint", "id": layer, "on": "layer", "points": [[-1.2, -0.6], [1.2, 0.6]], "size": 0.4, "colour": "#ff00ff"})
        return layer
    if kind == "text":
        layer = s.apply({"op": "add_text", "props": {"text": "HHHH", "size": 4.0, "color": "#ffee00"}})
        return layer
    raise AssertionError(kind)


def _layer(s, layer_id):
    return next(l for l in s.doc.layers if l.id == layer_id)


def _seen(s, layer_id) -> torch.Tensor:
    """The layer as it looks (effects and mask, not its opacity) at the canvas's resolution."""
    return layer_rgba(_layer(s, layer_id), s.doc.canvas, canvas_region(s.doc.canvas), s.ctx, bake_opacity=False)


def _inside() -> torch.Tensor:
    inside = torch.zeros(H, W, dtype=torch.bool)
    inside[10:30, 15:39] = True
    return inside


def _well_inside() -> torch.Tensor:
    """The selection less a pixel at its edge, where a raster finer than the canvas (a mask, a
    pixel layer) is sampled through a mip level that reaches across the edge."""
    inside = torch.zeros(H, W, dtype=torch.bool)
    inside[11:29, 16:38] = True
    return inside


def _well_outside() -> torch.Tensor:
    near = torch.zeros(H, W, dtype=torch.bool)
    near[9:31, 14:40] = True
    return ~near


def _premultiplied(rgba):
    return torch.cat([rgba[..., :3] * rgba[..., 3:4], rgba[..., 3:4]], dim=-1)


def _setup(s, kind):
    layer = _make(s, kind)
    s.new_history()
    return layer


@pytest.mark.parametrize("kind", KINDS)
def test_copy_with_a_selection_pastes_those_pixels_as_a_new_layer_where_they_were(session, kind):
    source = _setup(session, kind)
    before = _seen(session, source)
    assert float(before[_inside()][:, 3].max()) > 0.1, "the selection should hold something to copy"
    count = len(session.doc.layers)
    assert session.copy_pixels(source, BOX) == 1

    pasted = session.apply({"op": "paste_layers", "above": source})
    layers = [l.id for l in session.doc.layers]
    assert len(layers) == count + 1 and layers.index(pasted) == layers.index(source) + 1
    layer = _layer(session, pasted)
    assert isinstance(layer, ImageLayer) and layer.kind == "pixels" and layer.mask is None and not layer.effects
    got = _seen(session, pasted)
    inside = _inside()
    assert torch.allclose(_premultiplied(got)[inside], _premultiplied(before)[inside], atol=0.03)
    assert float(got[~inside][:, 3].max()) < 0.03  # nothing outside the selection
    assert torch.equal(_seen(session, source), before)  # copying changes nothing

    session.undo()  # one undo step
    assert [l.id for l in session.doc.layers] == layers[:-1] or pasted not in [l.id for l in session.doc.layers]
    assert len(session.doc.layers) == count


@pytest.mark.parametrize("kind", KINDS)
def test_cut_and_delete_empty_the_selection_and_keep_the_kind_of_layer(session, kind):
    source = _setup(session, kind)
    before = _seen(session, source)
    was = type(_layer(session, source))
    session.copy_pixels(source, BOX)  # Ctrl+X: copy, then clear
    session.apply({"op": "clear", "id": source, "on": "layer", "selection": BOX})
    after = _seen(session, source)
    inside = _inside()
    assert float(after[_well_inside()][:, 3].max()) < 0.02
    outside = _well_outside()
    assert torch.allclose(_premultiplied(after)[outside], _premultiplied(before)[outside], atol=0.03)
    assert type(_layer(session, source)) is was  # a CPPN or text layer stays live
    pasted = session.apply({"op": "paste_layers", "above": source})
    assert torch.allclose(_premultiplied(_seen(session, pasted))[inside], _premultiplied(before)[inside], atol=0.03)

    session.undo()
    session.undo()
    assert torch.allclose(_seen(session, source), before, atol=1e-4)


def test_copy_from_a_mask_pastes_the_mask_as_grey(session):
    source = _setup(session, "cppn")
    session.apply({"op": "clear", "id": source, "on": "mask", "selection": {"shape": "rect", "box": [-0.75, -0.5, 0.0, 0.5]}})
    session.copy_pixels(source, BOX, on="mask")
    pasted = session.apply({"op": "paste_layers", "above": source})
    got = _seen(session, pasted)
    # x 15..30 hidden (black), 30..39 shows (white), all opaque inside the selection
    assert float(got[20, 20, :3].max()) < 0.05 and float(got[20, 35, :3].min()) > 0.95
    assert float(got[_inside()][:, 3].min()) > 0.97


def test_copy_merged_takes_everything_that_shows(session):
    _make(session, "pixels")
    top = _make(session, "image")
    session.apply({"op": "set_layer", "id": top, "props": {"opacity": 0.5}})
    whole = composite_region(session.doc, canvas_region(session.doc.canvas), session.ctx)
    session.copy_pixels(top, BOX, merged=True)
    pasted = session.apply({"op": "paste_layers", "above": top})
    assert _layer(session, pasted).name == "Merged"
    got = _seen(session, pasted)
    inside = _inside()
    assert torch.allclose(_premultiplied(got)[inside], _premultiplied(whole)[inside], atol=0.03)


def test_an_inverted_selection_copies_everything_but_the_box(session):
    source = _setup(session, "cppn")
    session.copy_pixels(source, {**BOX, "invert": True})
    got = _seen(session, session.apply({"op": "paste_layers", "above": source}))
    assert float(got[_inside()][:, 3].max()) < 0.03
    assert float(got[~_inside()][:, 3].min()) > 0.97  # a CPPN is opaque


def test_an_empty_selection_copies_nothing_and_keeps_the_clipboard(session):
    source = _setup(session, "cppn")
    session.copy_layers([source])
    with pytest.raises(CommandError, match="nothing"):
        session.copy_pixels(source, {"shape": "rect", "box": [5.0, 5.0, 6.0, 6.0]})  # off the canvas
    pasted = session.apply({"op": "paste_layers"})
    assert _layer(session, pasted).name.endswith("copy") and type(_layer(session, pasted)) is type(_layer(session, source))


def test_pasted_pixels_can_be_filled_and_painted_inside_a_selection(session):
    source = _setup(session, "cppn")
    session.copy_pixels(source, BOX)
    pasted = session.apply({"op": "paste_layers", "above": source})
    session.apply({"op": "fill", "id": pasted, "on": "layer", "colour": "#0000ff", "selection": BOX})
    got = _seen(session, pasted)
    assert torch.allclose(got[20, 20], torch.tensor([0.0, 0.0, 1.0, 1.0]), atol=0.02)
    assert float(got[2, 2, 3]) < 0.02


def test_pasted_pixels_survive_opening_another_project(session, tmp_path):
    source = _setup(session, "pixels")
    before = _seen(session, source)
    session.copy_pixels(source, BOX)
    session.new(W, H, 72)
    pasted = session.apply({"op": "paste_layers"})
    got = _seen(session, pasted)
    assert torch.allclose(_premultiplied(got)[_inside()], _premultiplied(before)[_inside()], atol=0.03)


def test_copy_needs_a_layer(session):
    with pytest.raises(CommandError):
        session.copy_pixels("no-such-layer", BOX)


def test_an_image_pasted_from_another_app_goes_above_the_selected_layer(session):
    bottom = session.doc.layers[0].id
    session.apply({"op": "add_pixels"})
    asset = session.import_asset(_png(), "clipboard.png")["id"]
    pasted = session.apply({"op": "add_image", "asset": asset, "above": bottom})
    assert [l.id for l in session.doc.layers].index(pasted) == 1
    session.undo()
    assert len(session.doc.layers) == 2
