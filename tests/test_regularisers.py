"""The goals that act on the network and not on its picture: Range, Smooth, L1, L2, Whole neurons and Wiring."""

import json
import random

import pytest
import torch

from cppn_studio.app.session import CommandError
from cppn_studio.document.model import NetworkSpec
from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.net.cppn import build_network
from cppn_studio.train import regularise as R
from cppn_studio.train import trainer as T
from test_chunked_steps import _run, _session, _tight, _weights

CPU = torch.device("cpu")
WEIGHTS = ("l1", "l2", "neurons", "wiring")
KINDS = ("range", "smooth", *WEIGHTS)


def _goals(s, layer, *kinds, weight=100.0, keep=True, **props):
    """The session's picture goals (`keep`) and one goal of each of `kinds`."""
    pictures = [{"id": o.id, "kind": o.kind, "asset": o.asset, "metric": o.metric} for o in s.doc.layers[0].train.objectives if o.kind == "image"] if keep else []
    s.apply({"op": "set_train", "id": layer, "props": {"objectives": pictures + [{"id": k, "kind": k, "weight": weight} for k in kinds], **props}})


def _made(tmp_path, name, *kinds, net=None, **props):
    s, layer = _session(CPU, tmp_path, name)
    if net:
        s.apply({"op": "set_net", "id": layer, "props": net})
    _goals(s, layer, *kinds, **props)
    return s, layer


def _watched(spec, inputs):
    net = build_network(spec, "cpu")
    watch = []
    return net, net(inputs, torch.zeros(spec.z_dim), watch=watch), watch


NETS = [
    {},
    {"activations": ["tanh", "sin", "gauss"], "widths": [8, 6]},
    {"fourier": True, "fourier_dim": 8},
    {"activation": "sine"},
    {"activation": "mfn"},
    {"activation": "mfn", "widths": [8]},
    {"output": "oklab", "alpha": True},
]


@pytest.mark.parametrize("net", NETS)
def test_watching_the_neurons_does_not_change_the_picture(net):
    spec = NetworkSpec(**{"widths": [8, 6], "z_dim": 3, "seed": 2, **net})
    x = torch.randn(50, 3)
    net, out, watch = _watched(spec, x)
    assert torch.equal(out, net(x, torch.zeros(3)))
    assert [w.pre.shape[0] for w in watch] == [50] * len(watch)


def test_range_costs_nothing_until_a_neuron_reaches_its_flat_end():
    spec = NetworkSpec(widths=[4], activations=["tanh"], z_dim=1)
    seen = lambda pre, out: [R.Seen("tanh", torch.tensor([[pre]]), torch.tanh(torch.tensor([[pre]]))), R.Seen("out", torch.full((1, 3), out), None)]
    assert float(R.range_sum(seen(1.9, 4.9), spec)) == 0
    assert float(R.range_sum(seen(-5.0, 0.0), spec)) == pytest.approx(9.0)
    assert float(R.range_sum(seen(0.0, 7.0), spec)) == pytest.approx(4.0)


def test_range_leaves_alone_what_has_no_flat_end():
    big = torch.full((4, 2), 50.0)
    spec = NetworkSpec(output="mono", gradient_loop=True)  # its one output is raw
    for name in ("sin", "cos", "abs", "finer"):
        assert float(R.range_sum([R.Seen(name, big, big), R.Seen("out", big[:, :1], None)], spec)) == 0
    for name in ("tanh", "sigmoid", "gauss", "gabor"):
        assert float(R.range_sum([R.Seen(name, big, big), R.Seen("out", big[:, :1], None)], spec)) > 0


@pytest.mark.parametrize("net", NETS)
@pytest.mark.parametrize("kind", WEIGHTS)
def test_weight_goals_read_the_weights_between_neurons_only(net, kind):
    built = build_network(NetworkSpec(**{"widths": [8, 6], "z_dim": 3, "seed": 2, **net}), "cpu")
    value = R.of_weights(kind, built)
    value.backward()
    assert float(value.detach()) > 0
    pulled = {n for n, p in built.named_parameters() if p.grad is not None and bool((p.grad != 0).any())}
    assert "readout.weight" in pulled
    assert not [n for n in pulled if n.startswith(("proj", "amp", "freq", "phase", "waves", "filters", "zin")) or n.endswith("bias")]


def test_wiring_costs_more_the_further_apart_the_neurons():
    net = build_network(NetworkSpec(widths=[8, 8], z_dim=1), "cpu")
    cost = {}
    for row in (0, 7):
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.hidden[0].weight[row, 0] = 1.0
        cost[row] = float(R.of_weights("wiring", net).detach())
    assert cost[7] > 3 * cost[0] > 0


def test_smooth_is_about_the_same_at_any_training_resolution():
    spec = NetworkSpec(widths=[8, 6], z_dim=2, seed=3, coord_scale=1.0)
    values = []
    for n in (64, 128):
        a = (torch.arange(n) + 0.5) / n * 2 - 1
        y, x = torch.meshgrid(a, a, indexing="ij")
        _, _, watch = _watched(spec, torch.stack([x, y, torch.hypot(x, y)], -1).reshape(-1, 3))
        values.append(float(R.smooth(watch, n, n, None, n).detach()))
    assert values[1] == pytest.approx(values[0], rel=0.05)


SAMPLING = [{}, {"sampling": "grid"}, {"sampling": "scatter", "points": 3000}, {"sampling": "patches", "patches": 4, "patch_size": 32}, {"sampling": "patches", "patches": 4, "patch_size": 32, "whole_canvas": False}]


@pytest.mark.parametrize("props", SAMPLING)
def test_chunks_train_the_same_with_every_goal(tmp_path, monkeypatch, props):
    whole, layer = _made(tmp_path, "whole", *KINDS, **props)
    start = _weights(whole).clone()
    _run(whole, layer, 5)
    monkeypatch.setattr(T, "chunk_points", lambda spec: 700)
    chunked, layer = _made(tmp_path, "chunked", *KINDS, **props)
    monkeypatch.setattr(T, "room", _tight(chunked))
    _run(chunked, layer, 5)
    a, b = whole.trainer.last, chunked.trainer.last
    assert set(b["objectives"]) >= set(KINDS)
    for k in a["objectives"]:
        assert b["objectives"][k] == pytest.approx(a["objectives"][k], rel=1e-4), k
    assert torch.allclose(_weights(chunked), _weights(whole), atol=1e-5)
    assert float((_weights(whole) - start).abs().max()) > 1e-4


@pytest.mark.parametrize("kind", ("range", "smooth"))
def test_chunks_train_the_same_through_a_mirror(tmp_path, monkeypatch, kind):
    """A kaleidoscope reads only some spots of the canvas: Smooth compares those that touch."""
    runs = []
    for name in ("whole", "chunked"):
        s, layer = _session(CPU, tmp_path, name)
        s.apply({"op": "add_effect", "id": layer, "kind": "mirror"})
        fx = s.doc.layers[0].effects[0]
        assert T.shared_reads(s.doc.layers[0], s.doc.canvas, T.canvas_region(s.doc.canvas, 64, 43), CPU) is not None, fx.params
        _goals(s, layer, kind, sampling="grid")
        if name == "chunked":
            monkeypatch.setattr(T, "chunk_points", lambda spec: 300)
            monkeypatch.setattr(T, "room", _tight(s))
        _run(s, layer, 4)
        runs.append(s)
    assert runs[1].trainer.last["objectives"][kind] == pytest.approx(runs[0].trainer.last["objectives"][kind], rel=1e-4)
    assert torch.allclose(_weights(runs[1]), _weights(runs[0]), atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_each_goal_trains_alone_and_lowers_its_loss(tmp_path, kind):
    s, layer = _made(tmp_path, kind, kind, keep=False, lr=0.003, clip_norm=0.0)
    with torch.no_grad():  # far enough out for Range to have something to do
        for p in s.ctx.nets.get(s.doc.layers[0]).parameters():
            p.mul_(3.0)
    _run(s, layer, 1)
    first = s.trainer.last["objectives"][kind]
    s.train_run(60.0, until_step=40)
    assert 0 < s.trainer.last["objectives"][kind] < first


@pytest.mark.parametrize("net", [{"activation": "sine"}, {"activation": "mfn"}, {"activation": "sine", "output": "mono", "gradient_loop": True}])
def test_every_goal_trains_every_kind_of_network(tmp_path, net):
    s, layer = _made(tmp_path, "n", *KINDS, net=net)
    _run(s, layer, 2)
    s, layer = _made(tmp_path, "alone", "range", net=net, keep=False)
    _run(s, layer, 2)


@pytest.mark.parametrize("off", [{"weight": 0}, {"enabled": False}])
def test_a_goal_that_is_off_or_at_zero_costs_nothing(tmp_path, monkeypatch, off):
    s, layer = _made(tmp_path, "a")
    pictures = [{"id": o.id, "kind": o.kind, "asset": o.asset} for o in s.doc.layers[0].train.objectives]
    s.apply({"op": "set_train", "id": layer, "props": {"objectives": pictures + [{"id": k, "kind": k, **off} for k in KINDS]}})
    net, asked = s.ctx.nets.get(s.doc.layers[0]), []
    real = net.forward
    monkeypatch.setattr(net, "forward", lambda inputs, z: asked.append(1) or real(inputs, z))  # takes no watch
    monkeypatch.setattr(R, "of_weights", None)
    _run(s, layer, 2)
    assert asked and not set(KINDS) & set(s.trainer.last["objectives"])


def test_weight_goals_alone_do_not_draw_a_picture(tmp_path, monkeypatch):
    s, layer = _made(tmp_path, "a", *WEIGHTS, keep=False)
    monkeypatch.setattr(s.ctx.nets.get(s.doc.layers[0]), "forward", None)
    _run(s, layer, 2)


def test_only_a_file_with_one_of_these_goals_needs_the_newer_schema(tmp_path):
    s, layer = _made(tmp_path, "a")
    assert json.loads(doc_to_json(s.doc))["schema"] < 19
    for kind in KINDS:
        _goals(s, layer, kind)
        text = doc_to_json(s.doc)
        assert json.loads(text)["schema"] == 19
        assert doc_from_json(text).layers[0].train.objectives[-1].kind == kind


def test_these_goals_have_no_picture_and_no_chart(tmp_path):
    s, layer = _made(tmp_path, "a", *KINDS)
    for kind in KINDS:
        with pytest.raises(CommandError, match="no picture"):
            s.objective_aim(layer, kind)
        with pytest.raises(CommandError, match="no chart"):
            s.objective_chart(layer, kind)
