"""Warmup, cosine decay, gradient clipping and a slower rate for the first layer (plan item 18)."""

import json

import pytest
import torch

from cppn_studio.app.session import Session
from cppn_studio.document.model import TrainSpec
from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, validate
from cppn_studio.factory import random_document
from cppn_studio.train.trainer import learning_rate, slow_parameters

from test_training import _steps, _target_png


# ---- the schedule, step by step ----


def test_an_old_schedule_steps_down_as_before():
    spec = TrainSpec(lr=0.01, lr_decay=0.5, decay_every=10, warmup=0, schedule="step")
    assert [learning_rate(spec, s, 0) for s in (0, 9, 10, 25)] == pytest.approx([0.01, 0.01, 0.005, 0.0025])


def test_warmup_climbs_linearly_to_the_rate_and_then_holds():
    spec = TrainSpec(lr=0.01, warmup=10, schedule="step", lr_decay=1.0)
    assert learning_rate(spec, 0, 0) == pytest.approx(0.001)  # lr / warmup on the first step
    assert learning_rate(spec, 4, 0) == pytest.approx(0.005)
    assert learning_rate(spec, 9, 0) == pytest.approx(0.01)  # full by the end of the warmup
    assert learning_rate(spec, 50, 0) == pytest.approx(0.01)


def test_warmup_is_skipped_when_a_run_carries_on():
    spec = TrainSpec(lr=0.01, warmup=10, schedule="step", lr_decay=1.0)
    assert learning_rate(spec, 120, 120) == pytest.approx(0.01)


def test_cosine_falls_from_the_rate_to_its_end_at_the_step_limit():
    spec = TrainSpec(lr=0.01, warmup=0, schedule="cosine", lr_end=0.1, max_steps=100)
    assert learning_rate(spec, 0, 0) == pytest.approx(0.01)
    assert learning_rate(spec, 50, 0) == pytest.approx(0.01 * 0.55)
    assert learning_rate(spec, 100, 0) == pytest.approx(0.001)
    # a step limit counts the steps of this run, and so does the cosine
    assert learning_rate(spec, 250, 200) == pytest.approx(0.01 * 0.55)


def test_cosine_with_warmup_peaks_when_the_warmup_ends():
    spec = TrainSpec(lr=0.01, warmup=10, schedule="cosine", lr_end=0.0, max_steps=110)
    rates = [learning_rate(spec, s, 0) for s in range(111)]
    assert rates[0] == pytest.approx(0.001)
    assert max(rates) == pytest.approx(0.01) and rates.index(max(rates)) in (9, 10)
    assert rates[110] == pytest.approx(0.0, abs=1e-12)
    assert all(a >= b - 1e-12 for a, b in zip(rates[10:], rates[11:]))  # only down after the peak


def test_cosine_without_a_step_limit_keeps_the_stepped_decay():
    spec = TrainSpec(lr=0.01, warmup=0, schedule="cosine", lr_decay=0.5, decay_every=10, max_steps=0)
    assert learning_rate(spec, 25, 0) == pytest.approx(0.0025)


# ---- old files and new documents ----


def _doc_dict():
    doc = random_document(60, 40, 1, seed=1, preset="tiny")
    doc.layers[0].train = TrainSpec(grad_norm=True)
    return json.loads(doc_to_json(doc))


def test_a_file_saved_before_these_settings_trains_as_it_did():
    data = _doc_dict()
    for key in ("warmup", "schedule", "lr_end", "clip_norm", "first_lr"):
        del data["layers"][0]["train"][key]
    spec = doc_from_json(json.dumps(data)).layers[0].train
    assert (spec.warmup, spec.schedule, spec.clip_norm, spec.first_lr, spec.grad_norm) == (0, "step", 0.0, 1.0, True)


def test_new_training_settings_warm_up_decay_and_clip():
    spec = TrainSpec()
    assert (spec.warmup, spec.schedule, spec.clip_norm, spec.first_lr) == (100, "cosine", 1.0, 1.0)
    again = doc_from_json(doc_to_json(random_document(60, 40, 1, seed=1, preset="tiny")))
    assert again.layers[0].train is None or again.layers[0].train == spec


@pytest.mark.parametrize("change", [{"warmup": -1}, {"warmup": 1.5}, {"schedule": "plateau"}, {"lr_end": 1.5}, {"lr_end": -0.1}, {"clip_norm": -1}, {"clip_norm": float("nan")}, {"first_lr": 0}, {"first_lr": 20}])
def test_bad_schedule_settings_are_refused(change):
    doc = random_document(60, 40, 1, seed=1, preset="tiny")
    doc.layers[0].train = TrainSpec(**change)
    with pytest.raises(DocumentError, match="train"):
        validate(doc)


# ---- in a real run ----


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 120, "height_px": 80}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [16, 8], "z_dim": 4, "fourier": True, "fourier_dim": 8}})
    asset = s.import_asset(_target_png(), "target.png")["id"]
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "lr": 0.01, "objectives": [{"id": "img", "kind": "image", "asset": asset}]}})
    s.new_history()
    return s


def test_a_run_warms_up_and_records_the_rate_of_every_step(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"warmup": 5, "schedule": "step", "lr_decay": 1.0}})
    session.train_start(layer)
    _steps(session, 8)
    rates = [row[3] for row in session.trainer.history]
    assert rates == pytest.approx([0.002, 0.004, 0.006, 0.008, 0.01, 0.01, 0.01, 0.01])
    session.train_stop()
    session.train_start(layer)  # carrying on: no second warmup
    _steps(session, 1)
    assert session.trainer.history[-1][3] == pytest.approx(0.01)
    session.train_stop()


def test_a_run_with_a_step_limit_ends_near_the_end_rate(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"warmup": 0, "schedule": "cosine", "lr_end": 0.1, "max_steps": 10}})
    session.train_start(layer)
    session.train_run(10.0)
    rates = [row[3] for row in session.trainer.history]
    assert len(rates) == 10 and rates[0] == pytest.approx(0.01) and rates[-1] < 0.0015
    assert session.trainer.status == "stopped"


def test_clipping_bounds_the_gradient_norm(session, monkeypatch):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"warmup": 0, "clip_norm": 1e-4}})
    norms = []
    step = torch.optim.Adam.step

    def watch(opt, *a, **k):
        grads = [p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
        norms.append(float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))))
        return step(opt, *a, **k)

    monkeypatch.setattr(torch.optim.Adam, "step", watch)
    session.train_start(layer)
    _steps(session, 4)
    session.train_stop()
    assert len(norms) == 4 and max(norms) <= 1e-4 * 1.001


def test_without_clipping_the_gradient_is_left_alone(session, monkeypatch):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"warmup": 0, "clip_norm": 0}})
    norms = []
    step = torch.optim.Adam.step

    def watch(opt, *a, **k):
        grads = [p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
        norms.append(float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))))
        return step(opt, *a, **k)

    monkeypatch.setattr(torch.optim.Adam, "step", watch)
    session.train_start(layer)
    _steps(session, 2)
    session.train_stop()
    assert min(norms) > 1e-4


def test_the_fourier_features_and_first_layer_can_learn_slower(session):
    layer = session.doc.layers[0].id
    net = session.ctx.nets.get(session.doc.layers[0])
    slow = {id(p) for p in slow_parameters(net)}
    assert {id(p) for p in (net.proj.weight, net.amp, net.freq, net.phase, net.inp.weight, net.zin.weight)} <= slow
    assert not slow & {id(p) for p in net.hidden.parameters()} and not slow & {id(p) for p in net.readout.parameters()}

    session.apply({"op": "set_train", "id": layer, "props": {"warmup": 0, "first_lr": 0.1}})
    session.train_start(layer)
    _steps(session, 2)
    groups = session.trainer._opt.param_groups
    assert sorted(g["lr"] for g in groups) == pytest.approx([0.001, 0.01])
    rates = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert rates[id(net.freq)] == pytest.approx(0.001) and rates[id(net.hidden[0].weight)] == pytest.approx(0.01)
    # turned back off mid-run: one group again, and the optimiser keeps its memory
    before = session.trainer._opt.state[net.freq]["exp_avg"].clone()
    session.apply({"op": "set_train", "id": layer, "props": {"first_lr": 1.0}})
    _steps(session, 1)
    opt = session.trainer._opt
    assert len(opt.param_groups) == 1 and opt.state[net.freq]["step"] == 3
    assert not torch.equal(opt.state[net.freq]["exp_avg"], before)
    session.train_stop()


def test_with_no_slower_rate_there_is_one_group_as_before(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"warmup": 0}})
    session.train_start(layer)
    _steps(session, 1)
    assert len(session.trainer._opt.param_groups) == 1
    session.train_stop()
