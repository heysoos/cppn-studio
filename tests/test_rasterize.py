"""Rasterize: any live layer (CPPN, fill, an imported image) becomes a layer of pixels covering the
canvas, which the brush can paint. It looks the same afterwards, keeps its place, name, mask, blend,
opacity, colour settings and target role, and is one undo step."""

import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import ImageLayer, Transform
from cppn_studio.factory import new_fill_layer
from cppn_studio.net.coords import canvas_region

@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _image(s):
    # at the canvas's own resolution, where its pixels are the net's own values
    # premultiplied: under a fully hidden pixel the colour is anything
    rgba = composite_region(s.doc, canvas_region(s.doc.canvas, 300, 200), s.ctx)
    return torch.cat([rgba[..., :3] * rgba[..., 3:], rgba[..., 3:]], dim=-1)


def _mask_stroke(s, layer_id):
    s.apply({"op": "paint", "id": layer_id, "on": "mask", "points": [[-0.6, 0.1], [0.4, 0.3]], "size": 0.5, "feather": 0.0, "opacity": 1.0, "erase": True})


def test_a_cppn_layer_becomes_pixels_that_look_the_same(session):
    layer = session.doc.layers[0]
    session.apply({"op": "set_layer", "id": layer.id, "props": {"blend": "screen", "opacity": 0.7, "name": "Waves", "adjust": {"exposure": 0.3}}})
    before = _image(session)
    session.apply({"op": "rasterize_layer", "id": layer.id})
    after = session.doc.layers[0]
    assert isinstance(after, ImageLayer) and after.kind == "pixels"
    assert (after.id, after.name, after.blend, after.opacity) == (layer.id, "Waves", "screen", 0.7)
    assert [(e.kind, e.params) for e in after.effects] == [("tone_curve", {"curves": {"all": {"exposure": 0.3}}})]  # still live
    assert after.transform == Transform()
    assert session.ctx.assets.size(after.asset) == (300, 200)  # the canvas's full resolution
    assert torch.allclose(_image(session), before, atol=0.03)


def test_a_moved_fill_layer_keeps_where_it_was(session):
    fill = new_fill_layer("fill", fill="linear")  # as an older project has them
    session.doc.layers.append(fill)
    session.apply({"op": "set_layer", "id": fill.id, "props": {"transform": {"tx": 0.4, "rotation": 0.5, "scale": 0.6}}})
    before = _image(session)
    session.apply({"op": "rasterize_layer", "id": fill.id})
    assert session.doc.layers[-1].kind == "pixels" and session.doc.layers[-1].transform == Transform()
    assert torch.allclose(_image(session), before, atol=0.03)


def test_a_mask_that_moved_with_its_layer_stays_where_it_was(session):
    layer_id = session.doc.layers[0].id
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.5, "ty": -0.2, "rotation": 0.4, "scale": 0.8}}})
    _mask_stroke(session, layer_id)
    session.apply({"op": "set_mask_props", "id": layer_id, "props": {"linked": True}})
    before = _image(session)
    session.apply({"op": "rasterize_layer", "id": layer_id})
    assert torch.allclose(_image(session), before, atol=0.04)
    session.apply({"op": "set_layer", "id": layer_id, "props": {"transform": {"tx": 0.3}}})  # and it still moves with it
    assert session.doc.layers[0].mask.linked


def test_a_mask_fixed_to_the_canvas_is_kept_as_it_is(session):
    layer_id = session.doc.layers[0].id
    _mask_stroke(session, layer_id)
    mask = session.doc.layers[0].mask
    session.apply({"op": "rasterize_layer", "id": layer_id})
    assert session.doc.layers[0].mask == mask


def test_it_is_one_undo_step(session):
    layer_id = session.doc.layers[0].id
    before = _image(session)
    session.apply({"op": "rasterize_layer", "id": layer_id})
    session.undo()
    assert session.doc.layers[0].kind == "cppn"
    assert torch.allclose(_image(session), before, atol=1e-4)


def test_a_target_stays_a_target(session):
    layer_id = session.doc.layers[0].id
    session.apply({"op": "set_layer", "id": layer_id, "props": {"target": True}})
    session.apply({"op": "rasterize_layer", "id": layer_id})
    assert session.doc.layers[0].target


def test_a_layer_of_pixels_has_nothing_to_rasterize(session):
    session.apply({"op": "add_pixels"})
    with pytest.raises(CommandError):
        session.apply({"op": "rasterize_layer", "id": session.doc.layers[-1].id})
    with pytest.raises(CommandError):
        session.apply({"op": "rasterize_layer", "id": "nope"})


# ---- effects stay live through Rasterize, rebased to the baked (identity) transform

from cppn_studio.document.model import Effect

_MOVED = {"tx": 0.2, "ty": -0.1, "rotation": 0.4, "scale": 1.5}


def _rasterize_with_effect(s, kind, params):
    layer = s.doc.layers[0]
    s.apply({"op": "set_layer", "id": layer.id, "props": {"transform": _MOVED}})
    s.apply({"op": "add_effect", "id": layer.id, "kind": kind, "params": params})
    before = _image(s)
    s.apply({"op": "rasterize_layer", "id": layer.id})
    return before, _image(s)


def _inside(img, margin=40):
    # the live layer reads beyond the canvas edge and the pixels clamp there, so compare away from it
    return img[margin:-margin, margin:-margin]


@pytest.mark.parametrize(
    "kind, params",
    [("blur", {"radius": 0.04}), ("mirror", {"centre": [0.3, -0.2], "angle": 0.5, "segments": 2}), ("twirl", {"centre": [0.1, 0.2]})],
)
def test_rasterize_keeps_effects_and_the_look(session, kind, params):
    before, after = _rasterize_with_effect(session, kind, params)
    layer = session.doc.layers[0]
    assert isinstance(layer, ImageLayer) and [e.kind for e in layer.effects] == [kind] and layer.effects_on
    assert (_inside(after) - _inside(before)).abs().max() <= 2 / 255


def test_rasterize_wraps_a_mirror_axis_turned_past_its_range(session):
    # Mirror's axis repeats every full turn, which is its angle range: past it, the angle wraps round
    layer = session.doc.layers[0]
    session.apply({"op": "set_layer", "id": layer.id, "props": {"transform": {"tx": 0.1, "rotation": 3.0, "scale": 1.2}}})
    session.apply({"op": "add_effect", "id": layer.id, "kind": "mirror", "params": {"centre": [0.2, 0.1], "angle": 4.0, "segments": 2}})
    before = _image(session)
    session.apply({"op": "rasterize_layer", "id": layer.id})
    assert session.doc.layers[0].effects[0].params["angle"] == pytest.approx(7.0 - 2 * 3.14159265, abs=1e-3)
    assert (_inside(_image(session)) - _inside(before)).abs().max() <= 2 / 255
