"""What the weights view needs beyond the weights: where they stand (seed, preset, trained, edited,
training) and what to compare them with; a gain on a column or neuron; and, while training, which
way the gradient pulls each weight and how it is shared between the layers."""

import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import CommandError, Session
from cppn_studio.net.cppn import build_network


def _matrices(layers):
    out = []
    for m in layers:
        w = np.frombuffer(base64.b64decode(m["w"]), dtype=np.float32).reshape(m["rows"], m["cols"])
        b = None if m["b"] is None else np.frombuffer(base64.b64decode(m["b"]), dtype=np.float32)
        out.append((w, b))
    return out


def _target_png():
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random((48, 48, 3)) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [8, 6, 3], "z_dim": 2, "inputs": ["x", "y"]}})
    s.new_history()
    return s


def _lid(s):
    return s.doc.layers[0].id


def _trainable(s):
    lid = _lid(s)
    s.apply({"op": "set_canvas", "props": {"width_px": 120, "height_px": 80}})
    asset = s.import_asset(_target_png(), "t.png")["id"]
    s.apply({"op": "set_train", "id": lid, "props": {"resolution": 64, "warmup": 0, "clip_norm": 1e-6, "objectives": [{"id": "i", "kind": "image", "asset": asset}]}})
    return lid


# ------------------------------------------------------------------ status and ref


def test_status_seed_edited_and_ref(session):
    lid = _lid(session)
    view = session.weights(lid, ref=True)
    assert view["status"] == "seed" and view["ref"] is None
    assert "ref" not in session.weights(lid)
    session.apply({"op": "set_weights", "id": lid, "layer": 1, "neuron": 0, "input": 0, "value": 3.0})
    view = session.weights(lid, ref=True)
    assert view["status"] == "edited" and view["ref"]["name"] == "seed"
    seed = build_network(session.doc.layers[0].net, "cpu")
    ref = _matrices(view["ref"]["layers"])
    assert np.allclose(ref[1][0], seed.hidden[0].weight.detach().numpy())
    assert [m["rows"] for m in view["ref"]["layers"]] == [m["rows"] for m in view["layers"]]
    session.apply({"op": "reset_weights", "id": lid, "to": "seed"})
    assert session.weights(lid)["status"] == "seed"


def test_status_preset(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    p = next(p for p in s.presets.list() if p["name"] == "Acid Moire")
    lid = _lid(s)
    s.apply({"op": "apply_preset", "id": lid, "name": "Acid Moire", "props": p["net"], "z": p["z"]})
    assert s.weights(lid)["status"] == "preset"
    s.apply({"op": "scale_weights", "id": lid, "column": 1, "neuron": 0, "factor": 2.0})
    view = s.weights(lid, ref=True)
    assert view["status"] == "edited" and view["ref"]["name"] == "preset"


def test_status_training_and_trained_compare_with_the_original(session):
    lid = _trainable(session)
    before = _matrices(session.weights(lid)["layers"])
    session.train_start(lid)
    session.train_run(60.0, until_step=2)
    view = session.weights(lid, ref=True)
    assert view["status"] == "training" and view["ref"]["name"] == "original"
    assert np.allclose(_matrices(view["ref"]["layers"])[1][0], before[1][0])
    session.train_stop()
    view = session.weights(lid, ref=True)
    assert view["status"] == "trained" and view["ref"]["name"] == "original"
    session.apply({"op": "set_weights", "id": lid, "layer": 1, "neuron": 0, "input": 0, "value": 3.0})
    view = session.weights(lid, ref=True)
    assert view["status"] == "edited" and view["ref"]["name"] == "trained"


# ------------------------------------------------------------------ scale_weights


def _state(s):
    return {k: v.detach().cpu().clone() for k, v in s.ctx.nets.get(s.doc.layers[0]).state_dict().items()}


def test_scaling_a_neuron_scales_what_goes_in_and_out(session):
    lid = _lid(session)
    w0 = _state(session)
    session.apply({"op": "scale_weights", "id": lid, "column": 2, "neuron": 1, "factor": -0.5})
    w = _state(session)
    # column 2 is the output of hidden.0: its row 1 and bias 1 in, hidden.1's column 1 out
    assert torch.allclose(w["hidden.0.weight"][1], -0.5 * w0["hidden.0.weight"][1])
    assert torch.allclose(w["hidden.0.bias"][1], -0.5 * w0["hidden.0.bias"][1])
    assert torch.allclose(w["hidden.1.weight"][:, 1], -0.5 * w0["hidden.1.weight"][:, 1])
    assert torch.equal(w["hidden.0.weight"][0], w0["hidden.0.weight"][0])
    assert torch.equal(w["hidden.1.weight"][:, 0], w0["hidden.1.weight"][:, 0])
    assert session.state()["undo"]["undoLabel"] == "Scale weights"


def test_scaling_inputs_outputs_and_a_whole_column(session):
    lid = _lid(session)
    w0 = _state(session)
    session.apply({"op": "scale_weights", "id": lid, "column": 0, "neuron": 3, "factor": 0.0})  # z2: zin's column 1
    w = _state(session)
    assert torch.all(w["zin.weight"][:, 1] == 0) and torch.equal(w["inp.weight"], w0["inp.weight"])
    session.apply({"op": "scale_weights", "id": lid, "column": 4, "factor": 3.0})  # the outputs: the readout's rows
    assert torch.allclose(_state(session)["readout.weight"], 3 * w0["readout.weight"])
    session.apply({"op": "scale_weights", "id": lid, "column": 1, "factor": 2.0})  # all of the first layer
    w = _state(session)
    assert torch.allclose(w["inp.weight"], 2 * w0["inp.weight"])
    assert torch.allclose(w["hidden.0.weight"], 2 * w0["hidden.0.weight"])


def test_a_drag_scales_from_where_it_began(session):
    lid = _lid(session)
    w0 = _state(session)
    session.apply({"op": "scale_weights", "id": lid, "column": 2, "neuron": 1, "factor": 2.0}, "g1")
    session.apply({"op": "scale_weights", "id": lid, "column": 2, "neuron": 1, "factor": -1.0}, "g1")
    w = _state(session)
    assert torch.allclose(w["hidden.0.weight"][1], -w0["hidden.0.weight"][1])
    assert torch.allclose(w["hidden.1.weight"][:, 1], -w0["hidden.1.weight"][:, 1])
    session.apply({"op": "scale_weights", "id": lid, "column": 1, "neuron": 0, "factor": 0.0}, "g2")
    session.apply({"op": "scale_weights", "id": lid, "column": 1, "neuron": 0, "factor": 1.5}, "g2")
    w2 = _state(session)
    assert torch.allclose(w2["inp.weight"][0], 1.5 * w0["inp.weight"][0])
    assert torch.allclose(w2["hidden.1.weight"][:, 1], -w0["hidden.1.weight"][:, 1])  # the first drag stays
    session.undo()
    session.undo()
    assert all(torch.equal(_state(session)[k], w0[k]) for k in w0)
    assert not session.state()["undo"]["canUndo"]


@pytest.mark.parametrize(
    "cmd",
    [
        {"column": 5, "factor": 2.0},
        {"column": -1, "factor": 2.0},
        {"column": 1, "neuron": 8, "factor": 2.0},
        {"column": 1, "factor": float("nan")},
        {"column": 1},
    ],
)
def test_bad_scales_are_refused(session, cmd):
    with pytest.raises(CommandError):
        session.apply({"op": "scale_weights", "id": _lid(session), **cmd})


# ------------------------------------------------------------------ gradients


def _push(layers):
    return _matrices(layers)


def test_gradients_are_recorded_only_while_watched(session):
    lid = _trainable(session)
    assert session.grads(lid) is None
    session.train_start(lid)
    session.train_run(60.0, until_step=2)
    assert session.grads(lid) is None  # not watched
    session.set_watch_grads(True)
    session.train_run(60.0, until_step=6)
    g = session.grads(lid)
    assert g["step"] == 6 and g["of"] == 4 and g["clipped"] == 4  # clip_norm is tiny: every step clips
    assert len(g["shares"]) == 4 and all(len(row) == 4 and abs(sum(row) - 1) < 1e-4 for row in g["shares"])
    view = session.weights(lid)
    assert [(m["rows"], m["cols"], m["b"] is None) for m in g["layers"]] == [(m["rows"], m["cols"], m["b"] is None) for m in view["layers"]]
    push = _push(g["layers"])
    assert any(np.abs(w).sum() > 0 for w, _ in push)
    session.set_watch_grads(False)
    session.train_run(60.0, until_step=8)
    assert session.grads(lid)["of"] == 4  # nothing more recorded
    session.set_watch_grads(True)  # watching again starts afresh
    assert session.grads(lid) is None
    session.train_stop()
    assert session.grads(lid) is None


def test_the_push_is_minus_the_averaged_gradient(session):
    lid = _trainable(session)
    session.apply({"op": "set_train", "id": lid, "props": {"clip_norm": 0}})
    session.set_watch_grads(True)  # remembered for a run started later
    session.train_start(lid)
    trainer = session.trainer
    seen = []
    real_step = None

    # one step: the push is 0.07 * -grad of that step
    opt_step = trainer._optimizer

    def spy(net, spec):
        opt = opt_step(net, spec)
        if not getattr(opt, "_spied", False):
            original = opt.step

            def step(*a, **k):
                seen.append(net.hidden[0].weight.grad.detach().cpu().clone())
                return original(*a, **k)

            opt.step = step
            opt._spied = True
        return opt

    trainer._optimizer = spy
    session.train_run(60.0, until_step=1)
    g = session.grads(lid)
    assert g["clipped"] == 0 and g["of"] == 1
    push = _push(g["layers"])
    assert np.allclose(push[1][0], -0.07 * seen[0].numpy(), atol=1e-7)
    session.train_stop()


def test_grads_over_http_and_watching_over_the_socket(device, tmp_path):
    from fastapi.testclient import TestClient

    from cppn_studio.app.server import create_app
    from cppn_studio.app.worker import FAST

    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    lid = _lid(s)
    app = create_app(s, None, mads_per_sec=1e15)
    with TestClient(app, base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client:
        assert client.get(f"/api/layers/{lid}/grads").json() is None
        assert client.get(f"/api/layers/{lid}/weights?ref=1").json()["ref"] is None
        assert "ref" not in client.get(f"/api/layers/{lid}/weights").json()
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "watch_grads", "on": True})
            ws.send_json({"type": "hello"})
            while ws.receive_json()["type"] != "meta":
                pass
        app.state.worker.submit(lambda: None, priority=FAST).result(timeout=10)
        assert s.watch_grads is True


# ------------------------------------------------------------------ traces over steps


def _trace(raw):
    """The traces as {"steps", "sizes", "delta", "grad"}, each [[[+, -, |x|] per layer] per point]."""
    n, layers = len(raw["steps"]), len(raw["sizes"])
    v = np.frombuffer(base64.b64decode(raw["values"]), dtype=np.float32).reshape(n, layers, 4).astype(np.float64)
    kind = lambda a: [[[c[a], c[a + 1], c[a] - c[a + 1]] for c in row] for row in v]
    return {"steps": raw["steps"], "sizes": raw["sizes"], "delta": kind(0), "grad": kind(2)}


def test_traces_of_change_and_gradient_per_layer(session):
    lid = _trainable(session)
    session.apply({"op": "set_train", "id": lid, "props": {"clip_norm": 0}})
    session.set_watch_grads(True)
    session.train_start(lid)
    session.train_run(60.0, until_step=5)
    t = _trace(session.grads(lid)["trace"])
    layers = 4
    assert t["steps"] == [1, 2, 3, 4, 5]
    assert len(t["sizes"]) == layers
    assert t["sizes"][1] == 6 * 8 + 6  # hidden.0: its weights and biases
    for kind in ("delta", "grad"):
        assert len(t[kind]) == 5 and all(len(row) == layers and all(len(c) == 3 for c in row) for row in t[kind])
        for row in t[kind]:
            for pos, neg, mag in row:
                assert pos >= 0 and neg <= 0 and abs(mag - (pos - neg)) < 1e-5 * max(1.0, mag)
    assert any(c[2] > 0 for c in t["delta"][-1])  # the weights have moved
    assert any(c[2] > 0 for c in t["grad"][0])
    # the change is from the original the Δ view compares with, after the step
    layer = session.doc.layers[0]
    anchor = session.ctx.nets.anchor(layer)
    net = session.ctx.nets.get(layer)
    d = torch.cat([(net.hidden[0].weight.detach().cpu() - anchor["hidden.0.weight"]).flatten(), (net.hidden[0].bias.detach().cpu() - anchor["hidden.0.bias"]).flatten()])
    pos, neg, mag = t["delta"][-1][1]
    assert abs(pos - d.clamp(min=0).mean().item()) < 1e-6 and abs(neg - d.clamp(max=0).mean().item()) < 1e-6
    session.set_watch_grads(False)
    session.set_watch_grads(True)  # watching again starts afresh
    assert session.grads(lid) is None
    session.train_stop()


def test_the_gradient_trace_is_of_the_push(session):
    lid = _trainable(session)
    session.apply({"op": "set_train", "id": lid, "props": {"clip_norm": 0}})
    session.set_watch_grads(True)
    session.train_start(lid)
    trainer = session.trainer
    seen = []
    opt_step = trainer._optimizer

    def spy(net, spec):
        opt = opt_step(net, spec)
        if not getattr(opt, "_spied", False):
            original = opt.step

            def step(*a, **k):
                seen.append(torch.cat([net.hidden[0].weight.grad.flatten(), net.hidden[0].bias.grad.flatten()]).detach().cpu().clone())
                return original(*a, **k)

            opt.step = step
            opt._spied = True
        return opt

    trainer._optimizer = spy
    session.train_run(60.0, until_step=1)
    pos, neg, mag = _trace(session.grads(lid)["trace"])["grad"][0][1]
    push = -seen[0]
    assert abs(pos - push.clamp(min=0).mean().item()) < 1e-7
    assert abs(neg - push.clamp(max=0).mean().item()) < 1e-7
    assert abs(mag - push.abs().mean().item()) < 1e-7
    session.train_stop()


def test_a_long_trace_is_thinned(session, monkeypatch):
    from cppn_studio.train import trainer as trainer_module

    monkeypatch.setattr(trainer_module, "TRACE_POINTS", 8)
    lid = _trainable(session)
    session.set_watch_grads(True)
    session.train_start(lid)
    session.train_run(60.0, until_step=30)
    t = _trace(session.grads(lid)["trace"])
    assert 4 <= len(t["steps"]) <= 8
    assert len(t["delta"]) == len(t["grad"]) == len(t["steps"])
    gaps = {b - a for a, b in zip(t["steps"], t["steps"][1:])}
    assert len(gaps) == 1 and gaps.pop() >= 4  # evenly spaced, every few steps
    assert t["steps"][-1] > 22  # reaches near the latest step
    session.train_stop()
