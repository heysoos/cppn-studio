"""Reading a network's weights as a chain of matrices, and editing them by hand as commands: one
neuron's inputs and bias, one weight, or putting back the seeded start or zeros. Each is one undo step."""

import base64

import numpy as np
import pytest
import torch

from cppn_studio.app.session import CommandError, Session
from cppn_studio.net.cppn import build_network


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [8, 6, 3], "z_dim": 2, "inputs": ["x", "y"]}})
    s.new_history()
    return s


def _matrices(view):
    out = []
    for m in view["layers"]:
        w = np.frombuffer(base64.b64decode(m["w"]), dtype=np.float32).reshape(m["rows"], m["cols"])
        b = None if m["b"] is None else np.frombuffer(base64.b64decode(m["b"]), dtype=np.float32)
        out.append((w, b))
    return out


def _lid(s):
    return s.doc.layers[0].id


def test_the_view_is_the_chain_of_matrices_with_named_inputs(session):
    view = session.weights(_lid(session))
    shapes = [(m["rows"], m["cols"], m["b"] is not None) for m in view["layers"]]
    # the first layer reads x, y and the latent (no bias); then the hidden layers; the readout to r, g, b
    assert shapes == [(8, 4, False), (6, 8, True), (3, 6, True), (3, 3, False)]
    assert view["inputs"] == ["x", "y", "z1", "z2"]
    assert view["outputs"] == ["r", "g", "b"]
    net = session.ctx.nets.get(session.doc.layers[0])
    w0, _ = _matrices(view)[0]
    assert np.allclose(w0, torch.cat([net.inp.weight, net.zin.weight], 1).detach().cpu().numpy())


def test_set_a_neurons_inputs_and_bias_and_undo(session):
    lid = _lid(session)
    before = _matrices(session.weights(lid))
    key0 = session.state_key(session.doc.layers[0])
    session.apply({"op": "set_weights", "id": lid, "layer": 1, "neuron": 2, "weights": [0.5] * 8, "bias": -1.0})
    after = _matrices(session.weights(lid))
    assert np.allclose(after[1][0][2], 0.5) and after[1][1][2] == -1.0
    assert np.allclose(after[1][0][1], before[1][0][1])  # the other neurons are untouched
    assert session.state_key(session.doc.layers[0]) != key0  # the picture redraws
    assert session.state()["undo"]["undoLabel"] == "Edit weights"
    session.undo()
    assert np.allclose(_matrices(session.weights(lid))[1][0], before[1][0])
    session.redo()
    assert np.allclose(_matrices(session.weights(lid))[1][0][2], 0.5)


def test_one_weight_and_a_drag_is_one_undo_step(session):
    lid = _lid(session)
    before = _matrices(session.weights(lid))[0][0].copy()
    for v in (0.1, 0.2, 0.3):
        session.apply({"op": "set_weights", "id": lid, "layer": 0, "neuron": 4, "input": 3, "value": v}, gesture="drag-1")
    w = _matrices(session.weights(lid))[0][0]
    assert w[4, 3] == pytest.approx(0.3)
    assert len(session._undo) == 1
    session.undo()
    assert np.allclose(_matrices(session.weights(lid))[0][0], before)


def test_editing_keeps_the_training_original_and_steps(session):
    layer = session.doc.layers[0]
    session.ctx.nets.set_anchor(layer)
    session.doc.layers[0].trained_steps = 40
    session.apply({"op": "set_weights", "id": layer.id, "layer": 2, "neuron": 0, "input": 0, "value": 3.0})
    layer = session.doc.layers[0]
    assert session.ctx.nets.anchor(layer) is not None
    assert layer.trained_steps == 40


def test_reset_to_start_and_to_zero_at_every_scope(session):
    lid = _lid(session)
    layer = session.doc.layers[0]
    start = _matrices(session.weights(lid))
    session.apply({"op": "reset_weights", "id": lid, "to": "zero"})
    zero = _matrices(session.weights(lid))
    assert all(not w.any() and (b is None or not b.any()) for w, b in zero)
    session.apply({"op": "reset_weights", "id": lid, "to": "start", "layer": 1, "neuron": 3})
    m = _matrices(session.weights(lid))
    assert np.allclose(m[1][0][3], start[1][0][3]) and m[1][1][3] == start[1][1][3]
    assert not m[1][0][2].any()
    session.apply({"op": "reset_weights", "id": lid, "to": "start", "layer": 0, "neuron": 1, "input": 2})
    m = _matrices(session.weights(lid))
    assert m[0][0][1, 2] == start[0][0][1, 2] and m[0][0][1, 1] == 0
    session.apply({"op": "reset_weights", "id": lid, "to": "start", "layer": 2})
    assert np.allclose(_matrices(session.weights(lid))[2][0], start[2][0])
    session.apply({"op": "reset_weights", "id": lid, "to": "start"})
    assert all(np.allclose(a[0], b[0]) for a, b in zip(_matrices(session.weights(lid)), start))
    assert np.allclose(start[0][0][:, :2], build_network(layer.net, "cpu").inp.weight.detach().numpy())


def test_reset_to_original_needs_one(session):
    lid = _lid(session)
    with pytest.raises(CommandError):
        session.apply({"op": "reset_weights", "id": lid, "to": "original"})
    session.ctx.nets.set_anchor(session.doc.layers[0])
    start = _matrices(session.weights(lid))
    session.apply({"op": "reset_weights", "id": lid, "to": "zero"})
    session.apply({"op": "reset_weights", "id": lid, "to": "original", "layer": 1})
    assert np.allclose(_matrices(session.weights(lid))[1][0], start[1][0])


@pytest.mark.parametrize(
    "cmd",
    [
        {"layer": 9, "neuron": 0, "input": 0, "value": 1.0},
        {"layer": 0, "neuron": 8, "input": 0, "value": 1.0},
        {"layer": 0, "neuron": 0, "input": 4, "value": 1.0},
        {"layer": 0, "neuron": 0, "weights": [1.0, 2.0]},
        {"layer": 0, "neuron": 0, "bias": 1.0},  # the first layer has no bias
        {"layer": 1, "neuron": 0, "input": 0, "value": float("nan")},
    ],
)
def test_bad_edits_are_refused(session, cmd):
    with pytest.raises(CommandError):
        session.apply({"op": "set_weights", "id": _lid(session), **cmd})


def test_sine_and_mfn_networks_have_views_too(session):
    lid = _lid(session)
    for activation in ("sine", "mfn"):
        session.apply({"op": "set_net", "id": lid, "props": {"activation": activation}})
        view = session.weights(lid)
        assert view["layers"][0]["cols"] == 4 and view["layers"][-1]["rows"] == 3
        session.apply({"op": "set_weights", "id": lid, "layer": 0, "neuron": 0, "input": 0, "value": 0.25})
        assert _matrices(session.weights(lid))[0][0][0, 0] == pytest.approx(0.25)


def test_reset_only_a_neurons_bias(session):
    lid = _lid(session)
    start = _matrices(session.weights(lid))
    session.apply({"op": "set_weights", "id": lid, "layer": 1, "neuron": 2, "weights": [0.5] * 8, "bias": 3.0})
    session.apply({"op": "reset_weights", "id": lid, "to": "start", "layer": 1, "neuron": 2, "bias": True})
    m = _matrices(session.weights(lid))
    assert m[1][1][2] == start[1][1][2] and np.allclose(m[1][0][2], 0.5)
    with pytest.raises(CommandError):
        session.apply({"op": "reset_weights", "id": lid, "to": "start", "layer": 0, "neuron": 2, "bias": True})
