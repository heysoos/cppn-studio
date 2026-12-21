import torch

from cppn_studio.app.session import Session


def _label(s):
    return s.state()["undo"]["undoLabel"]


def test_on_off_layer_switches_name_what_they_did(tmp_path):
    s = Session(torch.device("cpu"), tmp_path / "work", tmp_path / "home", seed=4)
    lid = s.doc.layers[-1].id
    s.apply({"op": "set_layer", "id": lid, "props": {"target": True}})
    assert _label(s) == "Make target"
    s.apply({"op": "set_layer", "id": lid, "props": {"target": False}})
    assert _label(s) == "Remove target"
    s.apply({"op": "set_layer", "id": lid, "props": {"visible": False}})
    assert _label(s) == "Hide layer"
    s.apply({"op": "set_layer", "id": lid, "props": {"visible": True}})
    assert _label(s) == "Show layer"
