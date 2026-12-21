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


def test_a_sweep_over_several_layers_names_them_in_the_plural(tmp_path):
    s = Session(torch.device("cpu"), tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "add_cppn"})
    a, b = s.doc.layers[-2].id, s.doc.layers[-1].id
    for value, one, many in ((False, "Hide layer", "Hide layers"), (True, "Show layer", "Show layers")):
        s.apply({"op": "set_layer", "id": a, "props": {"visible": value}}, "g-vis-" + str(value))
        assert _label(s) == one
        s.apply({"op": "set_layer", "id": b, "props": {"visible": value}}, "g-vis-" + str(value))
        assert _label(s) == many
    for value, many in ((True, "Make targets"), (False, "Remove targets")):
        for lid in (a, b):
            s.apply({"op": "set_layer", "id": lid, "props": {"target": value}}, "g-tgt-" + str(value))
        assert _label(s) == many
    # the same layer back and forth in one sweep is still one layer
    s.apply({"op": "set_layer", "id": a, "props": {"visible": False}}, "g-one")
    s.apply({"op": "set_layer", "id": a, "props": {"visible": True}}, "g-one")
    s.apply({"op": "set_layer", "id": a, "props": {"visible": False}}, "g-one")
    assert _label(s) == "Hide layer"
