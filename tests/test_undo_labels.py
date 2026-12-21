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


def test_clip_and_effects_switches_name_which_way_they_went(tmp_path):
    # releasing a clip was labelled "Clip to the layer below", the opposite of what it did
    s = Session(torch.device("cpu"), tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "add_cppn"})
    lid = s.doc.layers[-1].id
    s.apply({"op": "set_layer", "id": lid, "props": {"clip": True}})
    assert _label(s) == "Clip to the layer below"
    s.apply({"op": "set_layer", "id": lid, "props": {"clip": False}})
    assert _label(s) == "Release clip"
    s.apply({"op": "set_layer", "id": lid, "props": {"effects_on": False}})
    assert _label(s) == "Effects off"
    s.apply({"op": "set_layer", "id": lid, "props": {"effects_on": True}})
    assert _label(s) == "Effects on"
