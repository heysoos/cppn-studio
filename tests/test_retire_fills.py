"""Fill layers are no longer a kind: the Fill tool fills a layer of pixels instead. A project saved
with fill layers still opens; each becomes a layer of pixels that looks the same (plan item 5)."""

import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import ImageLayer
from cppn_studio.factory import new_fill_layer
from cppn_studio.net.coords import canvas_region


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
    assert isinstance(layer, ImageLayer) and layer.paint
    assert (layer.id, layer.name, layer.opacity, layer.blend) == (fill.id, "Sky", 0.6, "multiply")
    assert torch.allclose(_image(other), before, atol=0.03)
    assert not other._undo  # opening is not an edit


@pytest.mark.parametrize("cmd", [{"op": "add_fill"}, {"op": "set_fill", "id": "x", "props": {}}])
def test_fill_layers_can_no_longer_be_made_or_changed(session, cmd):
    with pytest.raises(CommandError):
        session.apply(cmd)
