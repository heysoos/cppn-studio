"""Learning rates per column, neuron and weight of a CPPN layer, and freezing them: kept in the
layer's training settings (TrainSpec.rates), set with set_rate and cleared with reset_rates, and
applied to each update while it trains."""

import base64
import json
import io

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session
from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, train_spec, validate
from cppn_studio.net.cppn import build_network
from cppn_studio.net import weights as wview


def _matrices(layers):
    out = []
    for m in layers:
        w = np.frombuffer(base64.b64decode(m["w"]), dtype=np.float32).reshape(m["rows"], m["cols"]).copy()
        b = None if m["b"] is None else np.frombuffer(base64.b64decode(m["b"]), dtype=np.float32).copy()
        out.append((w, b))
    return out


def _target_png():
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random((48, 48, 3)) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _session(device, tmp_path, activation="tanh"):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [8, 6, 3], "z_dim": 2, "inputs": ["x", "y"], "activation": activation}})
    s.new_history()
    return s


@pytest.fixture
def session(device, tmp_path):
    return _session(device, tmp_path)


def _lid(s):
    return s.doc.layers[0].id


def _rates(s):
    return s.doc.layers[0].train.rates if s.doc.layers[0].train is not None else []


def _trainable(s, **props):
    lid = _lid(s)
    s.apply({"op": "set_canvas", "props": {"width_px": 48, "height_px": 32}})
    asset = s.import_asset(_target_png(), "t.png")["id"]
    s.apply({"op": "set_train", "id": lid, "props": {"resolution": 64, "warmup": 0, "clip_norm": 0, "objectives": [{"id": "i", "kind": "image", "asset": asset}], **props}})
    return lid


# ------------------------------------------------------------------ chain sizes


@pytest.mark.parametrize("activation", ["tanh", "sine", "mfn"])
def test_chain_sizes_match_the_chain(device, tmp_path, activation):
    s = _session(device, tmp_path, activation)
    layer = s.doc.layers[0]
    chain = wview.chain(build_network(layer.net, "cpu"))
    sizes = wview.chain_sizes(layer.net)
    assert len(sizes) == len(chain) + 1
    for l, (parts, _) in enumerate(chain):
        assert sum(p.shape[1] for p in parts) == sizes[l] and parts[0].shape[0] == sizes[l + 1]


# ------------------------------------------------------------------ set_rate


def test_set_rate_upserts_and_a_plain_entry_goes(session):
    lid = _lid(session)
    session.apply({"op": "set_rate", "id": lid, "column": 2, "scale": 0.5})
    assert _rates(session) == [{"column": 2, "neuron": None, "input": None, "scale": 0.5, "frozen": False}]
    session.apply({"op": "set_rate", "id": lid, "column": 2, "frozen": True})  # the scale is kept
    assert _rates(session) == [{"column": 2, "neuron": None, "input": None, "scale": 0.5, "frozen": True}]
    session.apply({"op": "set_rate", "id": lid, "column": 2, "neuron": 1, "input": 3, "scale": 2.0})
    assert len(_rates(session)) == 2
    session.apply({"op": "set_rate", "id": lid, "column": 2, "frozen": False})
    session.apply({"op": "set_rate", "id": lid, "column": 2, "scale": 1.0})  # back to plain: removed
    assert _rates(session) == [{"column": 2, "neuron": 1, "input": 3, "scale": 2.0, "frozen": False}]


def test_set_rate_labels_and_undo_redo(session):
    lid = _lid(session)
    session.apply({"op": "set_rate", "id": lid, "column": 1, "scale": 3.0})
    assert session._undo[-1].label == "Learning rate"
    session.apply({"op": "set_rate", "id": lid, "column": 1, "neuron": 0, "frozen": True})
    assert session._undo[-1].label == "Freeze"
    session.apply({"op": "set_rate", "id": lid, "column": 1, "neuron": 0, "frozen": False})
    assert session._undo[-1].label == "Unfreeze"
    session.undo()
    assert {"column": 1, "neuron": 0, "input": None, "scale": 1.0, "frozen": True} in _rates(session)
    session.undo()
    session.undo()
    assert _rates(session) == []
    session.redo()
    assert _rates(session) == [{"column": 1, "neuron": None, "input": None, "scale": 3.0, "frozen": False}]


def test_a_scroll_is_one_undo_step(session):
    lid = _lid(session)
    for scale in (1.2, 1.44, 1.728):
        session.apply({"op": "set_rate", "id": lid, "column": 3, "scale": scale}, gesture="scroll-1")
    assert len(session._undo) == 1 and _rates(session)[0]["scale"] == 1.728
    session.undo()
    assert _rates(session) == []


@pytest.mark.parametrize(
    "cmd",
    [
        {"column": 0, "scale": 2.0},  # the inputs have no weights into them
        {"column": 5, "scale": 2.0},  # columns 1..4 here
        {"column": 1, "neuron": 8, "scale": 2.0},  # column 1 has 8 neurons
        {"column": 4, "neuron": 0, "input": 3, "scale": 2.0},  # column 3 has 3 neurons
        {"column": 1, "input": 0, "scale": 2.0},  # an input needs a neuron
        {"column": 1, "scale": 11.0},
        {"column": 1, "scale": -1.0},
        {"column": 1, "scale": float("nan")},
        {"column": 1, "frozen": "yes"},
    ],
)
def test_set_rate_refuses_bad_commands(session, cmd):
    with pytest.raises(CommandError):
        session.apply({"op": "set_rate", "id": _lid(session), **cmd})
    assert _rates(session) == []


def test_only_cppn_layers(session):
    paint = session.apply({"op": "add_pixels"})
    with pytest.raises(CommandError):
        session.apply({"op": "set_rate", "id": paint, "column": 1, "scale": 2.0})
    with pytest.raises(CommandError):
        session.apply({"op": "reset_rates", "id": paint})
    with pytest.raises(CommandError):
        session.apply({"op": "set_rate", "id": "nope", "column": 1, "scale": 2.0})


# ------------------------------------------------------------------ reset_rates


def _fill(session):
    lid = _lid(session)
    for cmd in (
        {"column": 1, "scale": 2.0},
        {"column": 1, "neuron": 2, "frozen": True},
        {"column": 1, "neuron": 2, "input": 0, "scale": 0.5},
        {"column": 1, "neuron": 3, "input": 1, "scale": 0.5},
        {"column": 2, "neuron": 0, "scale": 0.0},
    ):
        session.apply({"op": "set_rate", "id": lid, **cmd})
    return lid


def _keys(session):
    return sorted((r["column"], -1 if r["neuron"] is None else r["neuron"], -1 if r["input"] is None else r["input"]) for r in _rates(session))


def test_reset_scopes(session):
    lid = _fill(session)
    session.apply({"op": "reset_rates", "id": lid, "column": 1, "neuron": 2, "input": 0})
    assert _keys(session) == [(1, -1, -1), (1, 2, -1), (1, 3, 1), (2, 0, -1)]
    assert session._undo[-1].label == "Reset learning rates"
    session.undo()
    session.apply({"op": "reset_rates", "id": lid, "column": 1, "neuron": 2})
    assert _keys(session) == [(1, -1, -1), (1, 3, 1), (2, 0, -1)]
    session.apply({"op": "reset_rates", "id": lid, "column": 1})
    assert _keys(session) == [(2, 0, -1)]
    session.undo()
    session.undo()
    session.apply({"op": "reset_rates", "id": lid})
    assert _rates(session) == []
    session.apply({"op": "reset_rates", "id": lid})  # nothing left to reset: fine
    with pytest.raises(CommandError):
        session.apply({"op": "reset_rates", "id": lid, "column": 9})


# ------------------------------------------------------------------ document


def test_rates_save_load_and_validate(session):
    lid = _fill(session)
    doc = doc_from_json(doc_to_json(session.doc))
    assert doc.layers[0].train.rates == _rates(session)
    assert train_spec({"lr": 0.01}).rates == []  # older files: none
    layer = doc.layers[0]
    for bad in (
        [{"column": 1, "neuron": None, "input": None, "scale": 1.0, "frozen": False}] * 2,
        [{"column": 1, "neuron": None, "input": None, "scale": 1.0, "frozen": 1}],
        [{"column": 1, "neuron": 0, "input": 99, "scale": 1.0, "frozen": False}],
        [{"column": 1, "scale": 1.0, "frozen": False}],
        ["column 1"],
    ):
        layer.train.rates = bad
        with pytest.raises(DocumentError):
            validate(doc)


def test_a_smaller_network_drops_rates_it_no_longer_has(session):
    lid = _fill(session)
    session.apply({"op": "set_rate", "id": lid, "column": 2, "neuron": 5, "scale": 2.0})
    session.apply({"op": "set_net", "id": lid, "props": {"widths": [4, 4]}})
    assert _keys(session) == [(1, -1, -1), (1, 2, -1), (1, 2, 0), (1, 3, 1), (2, 0, -1)]


# ------------------------------------------------------------------ training


def _state(session):
    return _matrices(session.weights(_lid(session))["layers"])


def test_frozen_parts_do_not_move_while_others_do(session):
    lid = _trainable(session, optimizer="adam", lr=0.01)
    session.apply({"op": "set_rate", "id": lid, "column": 2, "frozen": True})  # chain layer 1, all of it
    session.apply({"op": "set_rate", "id": lid, "column": 3, "neuron": 1, "frozen": True})  # chain layer 2, row 1
    session.apply({"op": "set_rate", "id": lid, "column": 1, "neuron": 4, "input": 2, "frozen": True})  # one weight
    before = _state(session)
    session.train_start(lid)
    session.train_run(60.0, until_step=3)
    after = _state(session)
    session.train_stop()
    assert np.array_equal(after[1][0], before[1][0]) and np.array_equal(after[1][1], before[1][1])
    assert np.array_equal(after[2][0][1], before[2][0][1]) and after[2][1][1] == before[2][1][1]
    assert not np.array_equal(after[2][0][0], before[2][0][0])
    assert after[0][0][4, 2] == before[0][0][4, 2]
    assert not np.array_equal(np.delete(after[0][0][4], 2), np.delete(before[0][0][4], 2))
    assert not np.array_equal(after[3][0], before[3][0])


def test_rates_change_mid_run_without_restarting(session):
    lid = _trainable(session, optimizer="adam", lr=0.01)
    session.train_start(lid)
    trainer = session.trainer
    session.train_run(60.0, until_step=2)
    session.apply({"op": "set_rate", "id": lid, "column": 4, "frozen": True})
    assert session.trainer is trainer and trainer.status == "running"
    before = _state(session)
    session.train_run(60.0, until_step=4)
    after = _state(session)
    assert trainer.step == 4
    assert np.array_equal(after[3][0], before[3][0])
    assert not np.array_equal(after[1][0], before[1][0])
    session.apply({"op": "reset_rates", "id": lid})
    session.train_run(60.0, until_step=5)
    assert not np.array_equal(_state(session)[3][0], after[3][0])
    session.train_stop()


def test_half_a_rate_halves_an_sgd_update(device, tmp_path):
    deltas = []
    for rated in (False, True):
        s = _session(device, tmp_path / str(rated))
        lid = _trainable(s, optimizer="sgd", lr=0.5)
        if rated:
            s.apply({"op": "set_rate", "id": lid, "column": 2, "scale": 0.5})
            s.apply({"op": "set_rate", "id": lid, "column": 3, "neuron": 0, "scale": 0.5})
            s.apply({"op": "set_rate", "id": lid, "column": 3, "neuron": 0, "input": 1, "scale": 0.5})
        before = _state(s)
        s.train_start(lid)
        s.train_run(60.0, until_step=1)
        after = _state(s)
        s.train_stop()
        deltas.append([(a[0] - b[0], None if a[1] is None else a[1] - b[1]) for a, b in zip(after, before)])
    plain, rated = deltas
    assert np.abs(plain[1][0]).max() > 0
    assert np.allclose(rated[1][0], 0.5 * plain[1][0], atol=1e-6) and np.allclose(rated[1][1], 0.5 * plain[1][1], atol=1e-6)
    assert np.allclose(rated[0][0], plain[0][0], atol=1e-6)  # untouched
    w = 0.5 * plain[2][0][0]
    w[1] *= 0.5  # neuron and weight entries multiply
    assert np.allclose(rated[2][0][0], w, atol=1e-6) and np.allclose(rated[2][0][1:], plain[2][0][1:], atol=1e-6)
    assert np.isclose(rated[2][1][0], 0.5 * plain[2][1][0], atol=1e-6)  # biases: column and neuron only


def test_no_rates_costs_nothing(session):
    lid = _trainable(session)
    session.train_start(lid)
    session.train_run(60.0, until_step=1)
    assert session.trainer._rate_masks is None
    session.train_stop()


# ------------------------------------------------------------------ the colour layer (Out) kept fixed


def _out_frozen(session):
    out = len(wview.chain_sizes(session.doc.layers[0].net)) - 1
    return [r for r in _rates(session) if (r["column"], r["neuron"], r["input"]) == (out, None, None) and r["frozen"]]


def test_an_old_freeze_readout_file_loads_as_a_frozen_out_column(session):
    lid = _lid(session)
    session.apply({"op": "set_rate", "id": lid, "column": 1, "scale": 2.0})
    data = json.loads(doc_to_json(session.doc))
    data["layers"][0]["train"]["trainable"] = "freeze_readout"
    doc = doc_from_json(json.dumps(data))
    spec = doc.layers[0].train
    assert spec.trainable == "all"
    assert {(r["column"], r["neuron"], r["input"], r["scale"], r["frozen"]) for r in spec.rates} == {(1, None, None, 2.0, False), (4, None, None, 1.0, True)}
    validate(doc)


def test_set_train_freeze_readout_freezes_the_out_column(session):
    lid = _lid(session)
    session.apply({"op": "set_train", "id": lid, "props": {"trainable": "freeze_readout"}})
    assert session.doc.layers[0].train.trainable == "all"
    assert len(_out_frozen(session)) == 1
    session.undo()
    assert not _out_frozen(session)


def test_a_frozen_out_column_follows_the_out_column_when_layers_change(session):
    lid = _lid(session)
    session.apply({"op": "set_rate", "id": lid, "column": 4, "frozen": True})
    session.apply({"op": "set_net", "id": lid, "props": {"widths": [4, 4]}})
    assert len(_out_frozen(session)) == 1
    session.apply({"op": "set_net", "id": lid, "props": {"widths": [4, 4, 4, 4]}})
    assert len(_out_frozen(session)) == 1
    assert [r["column"] for r in _rates(session)] == [5]
