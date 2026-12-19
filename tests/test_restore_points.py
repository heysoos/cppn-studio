"""Where a layer's weights can be put back to: the seed's draw, the weights a preset loaded, and
where training last stopped. Each restore point follows undo, copies and the project file."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session
from cppn_studio.net.cppn import build_network
from cppn_studio.project.file import load_project, save_project


def _preset(store, name):
    return next(p for p in store.list() if p["name"] == name)


def _state(s):
    return {k: v.detach().cpu().clone() for k, v in s.ctx.nets.get(s.doc.layers[0]).state_dict().items()}


def _same(a, b):
    return all(torch.equal(a[k].cpu(), b[k].cpu()) for k in b)


def _target_png():
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random((48, 48, 3)) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def preset_session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    p = _preset(s.presets, "Acid Moire")
    s.apply({"op": "apply_preset", "id": s.doc.layers[0].id, "name": "Acid Moire", "props": p["net"], "z": p["z"]})
    return s


def _scribble(s):
    lid = s.doc.layers[0].id
    s.apply({"op": "set_weights", "id": lid, "layer": 1, "neuron": 0, "input": 0, "value": 3.0})
    s.apply({"op": "set_weights", "id": lid, "layer": 1, "neuron": 1, "bias": -2.0})


def test_restoring_a_preset_layer_goes_back_to_the_presets_weights_not_the_seed(preset_session):
    s, lid = preset_session, preset_session.doc.layers[0].id
    loaded = _state(s)
    assert s.weights(lid)["restore"] == ["seed", "preset"]
    _scribble(s)
    s.apply({"op": "reset_weights", "id": lid, "layer": 1, "neuron": 0, "to": "preset"})
    have = _state(s)
    assert torch.equal(have["hidden.0.weight"][0], loaded["hidden.0.weight"][0])
    assert have["hidden.0.bias"][1] == -2.0  # only the named neuron
    s.apply({"op": "reset_weights", "id": lid, "to": "preset"})
    assert _same(_state(s), loaded)
    assert s.state()["undo"]["undoLabel"] == "Weights to preset"
    s.apply({"op": "reset_weights", "id": lid, "to": "seed"})
    assert _same(_state(s), build_network(s.doc.layers[0].net, "cpu").state_dict())


def test_the_preset_point_follows_undo_and_goes_when_the_network_is_rebuilt(preset_session):
    s, lid = preset_session, preset_session.doc.layers[0].id
    s.undo()
    assert s.weights(lid)["restore"] == ["seed"]
    with pytest.raises(CommandError):
        s.apply({"op": "reset_weights", "id": lid, "to": "preset"})
    s.redo()
    assert s.weights(lid)["restore"] == ["seed", "preset"]
    s.apply({"op": "reseed", "id": lid, "seed": 9})
    assert s.weights(lid)["restore"] == ["seed"]


def test_training_keeps_where_it_stopped_as_a_restore_point(preset_session):
    s, lid = preset_session, preset_session.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 120, "height_px": 80}})
    asset = s.import_asset(_target_png(), "t.png")["id"]
    s.apply({"op": "set_train", "id": lid, "props": {"resolution": 64, "warmup": 0, "objectives": [{"id": "i", "kind": "image", "asset": asset}]}})
    loaded = _state(s)
    s.train_start(lid)
    s.train_run(60.0, until_step=3)
    s.train_stop()
    trained = _state(s)
    assert not _same(trained, loaded)
    assert s.weights(lid)["restore"] == ["seed", "preset", "trained"]
    _scribble(s)
    s.apply({"op": "reset_weights", "id": lid, "to": "trained"})
    assert _same(_state(s), trained)
    s.apply({"op": "reset_weights", "id": lid, "to": "preset"})
    assert _same(_state(s), loaded)
    s.undo()
    s.undo()  # the two restores, the two hand edits, then the training
    s.undo()
    s.undo()
    s.undo()
    assert s.weights(lid)["restore"] == ["seed", "preset"]


def test_restore_points_are_saved_with_the_project_and_copied_with_the_layer(preset_session, device, tmp_path):
    s, lid = preset_session, preset_session.doc.layers[0].id
    loaded = _state(s)
    _scribble(s)
    path = tmp_path / "p.cppn"
    save_project(path, s.doc, s.ctx.nets, s.ctx.assets)
    doc, nets, _ = load_project(path, device, tmp_path / "w2")
    assert _same(nets.mark(doc.layers[0], "preset"), loaded)
    s.apply({"op": "duplicate_layer", "id": lid})
    dup = s.doc.layers[1]
    assert s.weights(dup.id)["restore"] == ["seed", "preset"]
    s.copy_layers([lid])
    s.apply({"op": "paste_layers"})
    assert s.weights(s.doc.layers[-1].id)["restore"] == ["seed", "preset"]


def test_start_still_means_the_seed(preset_session):
    s, lid = preset_session, preset_session.doc.layers[0].id
    s.apply({"op": "reset_weights", "id": lid, "to": "start"})
    assert _same(_state(s), build_network(s.doc.layers[0].net, "cpu").state_dict())


def test_a_layer_trained_before_restore_points_were_kept_opens_with_its_weights_as_trained(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0]
    layer.trained_steps = 50  # as an older project file has it: trained, but no restore point
    state = _state(s)
    path = tmp_path / "old.cppn"
    save_project(path, s.doc, s.ctx.nets, s.ctx.assets)
    doc, nets, _ = load_project(path, device, tmp_path / "w2")
    assert _same(nets.mark(doc.layers[0], "trained"), state)
