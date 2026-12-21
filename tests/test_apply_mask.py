"""Apply mask: the layer's mask is baked into its pixels' alpha and removed, as one undo step. The
picture does not change. A CPPN or fill layer is rasterized first, as Rasterize does."""

import numpy as np
import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import ImageLayer
from cppn_studio.net.coords import canvas_region


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _image(s):
    rgba = composite_region(s.doc, canvas_region(s.doc.canvas, 300, 200), s.ctx)
    return torch.cat([rgba[..., :3] * rgba[..., 3:], rgba[..., 3:]], dim=-1)


def _mask_stroke(s, layer_id):
    s.apply({"op": "paint", "id": layer_id, "on": "mask", "points": [[-0.6, 0.1], [0.4, 0.3]], "size": 0.5, "feather": 0.0, "opacity": 1.0, "erase": True})


def test_a_cppn_layer_is_rasterized_with_its_mask_in_its_alpha(session):
    layer_id = session.doc.layers[0].id
    _mask_stroke(session, layer_id)
    before = _image(session)
    session.apply({"op": "apply_mask", "id": layer_id})
    after = session.doc.layers[0]
    assert isinstance(after, ImageLayer) and after.kind == "pixels" and after.mask is None
    assert torch.allclose(_image(session), before, atol=0.03)
    assert float(_image(session)[..., 3].min()) < 0.5  # the hole is really in the pixels


def test_a_pixel_layer_keeps_its_pixels_and_loses_the_mask(session):
    session.apply({"op": "add_pixels"})
    layer = session.doc.layers[-1]
    session.apply({"op": "paint", "id": layer.id, "on": "layer", "points": [[-0.5, 0.0], [0.5, 0.2]], "size": 0.8, "colour": "#ff8800"})
    _mask_stroke(session, layer.id)
    asset_before = session.doc.layers[-1].asset
    before = _image(session)
    session.apply({"op": "apply_mask", "id": layer.id})
    after = session.doc.layers[-1]
    assert after.mask is None and after.kind == "pixels" and after.asset != asset_before
    assert torch.allclose(_image(session), before, atol=0.03)


def test_a_mask_from_a_layer_is_frozen_as_it_looks(session):
    session.apply({"op": "add_pixels"})
    src = session.doc.layers[-1]
    session.apply({"op": "paint", "id": src.id, "on": "layer", "points": [[-0.5, 0.0], [0.5, 0.2]], "size": 0.6, "colour": "#ffffff"})
    cppn = session.doc.layers[0]
    session.apply({"op": "set_mask", "id": cppn.id, "mask": {"layer": src.id, "channel": "alpha"}})
    before = _image(session)
    session.apply({"op": "apply_mask", "id": cppn.id})
    assert session.doc.layers[0].mask is None
    assert torch.allclose(_image(session), before, atol=0.03)


def test_apply_mask_is_one_undo_step(session):
    layer_id = session.doc.layers[0].id
    _mask_stroke(session, layer_id)
    session.new_history()
    session.apply({"op": "apply_mask", "id": layer_id})
    session.undo()
    assert session.doc.layers[0].kind == "cppn" and session.doc.layers[0].mask is not None


def test_apply_mask_keeps_effects_live(session):
    layer_id = session.doc.layers[0].id
    session.apply({"op": "add_effect", "id": layer_id, "kind": "blur", "params": {"radius": 0.01}})
    _mask_stroke(session, layer_id)
    session.apply({"op": "apply_mask", "id": layer_id})
    assert [e.kind for e in session.doc.layers[0].effects] == ["blur"]


def test_apply_mask_needs_a_mask(session):
    with pytest.raises(CommandError, match="no mask"):
        session.apply({"op": "apply_mask", "id": session.doc.layers[0].id})
    with pytest.raises(CommandError):
        session.apply({"op": "apply_mask", "id": "nope"})
