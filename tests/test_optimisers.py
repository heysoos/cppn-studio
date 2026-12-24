"""The optimisers and the weight constraint: what each promises about the weights, saving and resuming.
As in test_training_logic, nothing here asks a loss to fall by some amount."""

import json

import pytest
import torch
from test_training_logic import Run

from cppn_studio.app.session import Session
from cppn_studio.document.model import NetworkSpec, TrainSpec
from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.net.cppn import build_network
from cppn_studio.train import constrain, optimisers
from cppn_studio.train.trainer import EASE

NEW = ("muon", "madam", "langevin")
WIDE = {"widths": [16, 12, 8], "init": "sparse", "init_k": 3}


def _layer(run):
    return next(l for l in run.session.doc.layers if l.id == run.layer_id)


def _net(run):
    return run.session.ctx.nets.get(_layer(run))


def _original(run):
    return run.session.ctx.nets.anchor(_layer(run))


def _values(w):
    return torch.linalg.svdvals(w.detach().double())


def _train(run, steps, **props):
    """Carry the run on for `steps` more steps, with these settings."""
    s = run.session
    s.train_stop()
    s.apply({"op": "set_train", "id": run.layer_id, "props": {**props, "max_steps": 0}})
    s.train_start(run.layer_id)
    until = s.trainer.step + steps
    s.train_run(60.0, until_step=until)
    trainer = s.trainer
    assert trainer.step == until, trainer.message
    s.train_stop()
    return trainer


@pytest.mark.parametrize("net", [{}, {"fourier": True, "fourier_dim": 8}, {"fourier": True, "fourier_dim": 8, "fourier_mode": "gaussian"}, {"activation": "sine"}, {"activation": "mfn"}], ids=["tanh", "classic", "gaussian", "sine", "mfn"])
@pytest.mark.parametrize("constraint", ["none", "singular"])
@pytest.mark.parametrize("name", NEW)
def test_every_optimiser_trains_every_network(tmp_path, name, constraint, net):
    run = Run(tmp_path, net=net, train={"optimizer": name, "weight_constraint": constraint}, steps=12)
    after = _net(run).state_dict()
    assert all(torch.isfinite(w).all() for w in after.values())
    assert any(not torch.equal(w.cpu(), _original(run)[k].cpu()) for k, w in after.items())


def test_madam_never_changes_a_sign_or_moves_a_zero(tmp_path):
    run = Run(tmp_path, net=WIDE, train={"optimizer": "madam", "lr": 0.05, "warmup": 0}, steps=30)
    zeros = 0
    for name, p in _net(run).named_parameters():
        if p.dim() == 2:
            assert torch.equal(torch.sign(p.detach()), torch.sign(_original(run)[name])), name
            zeros += int((p == 0).sum())
    assert zeros > 0


def test_madam_keeps_signs_where_a_layer_learns_faster(tmp_path):
    rates = [{"column": 2, "neuron": None, "input": None, "scale": 10, "frozen": False}]
    run = Run(tmp_path, net=WIDE, train={"optimizer": "madam", "lr": 0.05, "warmup": 0, "rates": rates}, steps=20)
    w = _net(run).hidden[0].weight.detach()
    assert torch.equal(torch.sign(w), torch.sign(_original(run)["hidden.0.weight"]))


def test_muon_evens_out_a_step():
    g = torch.outer(torch.randn(24), torch.randn(10)) + 0.05 * torch.randn(24, 10)
    before, after = _values(g), _values(optimisers._orthogonal(g))
    assert before[0] / before[-1] > 10 * after[0] / after[-1]
    assert optimisers._orthogonal(g).square().mean().item() == pytest.approx(1, rel=1e-3)


def test_muon_leaves_small_matrices_and_the_waves_to_adam():
    net = build_network(NetworkSpec(widths=[16, 8, 3], fourier=True, fourier_dim=8, fourier_mode="gaussian"), "cpu")
    rules = optimisers._rules("muon", net)
    assert {n for n, p in net.named_parameters() if rules[id(p)] == "muon"} == {"hidden.0.weight"}


def _wander(steps, seed, temperature=1.0, lr=2e-3):
    torch.manual_seed(seed)
    net = build_network(NetworkSpec(widths=[32, 32], init="normal"), "cpu")
    original = {k: v.clone() for k, v in net.state_dict().items()}
    spec = TrainSpec(optimizer="langevin", temperature=temperature, lr=lr)
    opt = optimisers.build(spec, net, list(net.parameters()), {})
    optimisers.tune(opt, spec)
    optimisers.refer(opt, net, original)
    for _ in range(steps):
        for p in net.parameters():
            p.grad = torch.zeros_like(p)  # no goal pulls
        opt.step()
    return net, original


def test_langevin_wanders_without_the_weights_growing():
    net, original = _wander(1500, 1)
    w, w0 = net.hidden[0].weight.detach(), original["hidden.0.weight"]
    assert (w - w0).std() > 0.5 * w0.std()  # it did go somewhere
    assert 0.8 < (w.std() / w0.std()).item() < 1.25


def test_langevin_repeats_with_the_seed_and_is_still_at_temperature_0():
    a, b, c = (_wander(5, seed)[0].hidden[0].weight for seed in (1, 1, 2))
    assert torch.equal(a, b) and not torch.equal(a, c)
    net, original = _wander(5, 1, temperature=0.0)
    assert all(torch.equal(w, original[k]) for k, w in net.state_dict().items())


@pytest.mark.parametrize("name", ["adam", "sgd", *NEW])
def test_singular_values_hold_and_the_weights_still_move(tmp_path, name):
    run = Run(tmp_path, net=WIDE, train={"optimizer": name, "lr": 0.01, "warmup": 0, "weight_constraint": "singular"}, steps=20)
    for key, p in constrain.matrices(_net(run)):
        first = _original(run)[key]
        assert torch.allclose(_values(p), _values(first), atol=2e-3 * float(_values(first)[0])), key
        assert not torch.equal(p.detach(), first), key


def test_less_strength_lets_singular_values_stray_within_the_slack():
    w0 = torch.randn(12, 6)
    s0 = _values(w0).flip(0)
    for strength in (0.3, 0.7, 1.0):
        w = w0 * 50
        constrain.hold_singular([(w, s0)], strength)
        assert torch.allclose(_values(w).flip(0), s0 * constrain.slack(strength), rtol=0.02)
        once = w.clone()
        constrain.hold_singular([(w, s0)], strength)  # holding it again changes nothing
        assert torch.allclose(w, once, rtol=1e-4, atol=1e-5)
    w = w0.clone()
    constrain.hold_singular([(w, s0)], 0.0)
    assert torch.equal(w, w0)


@pytest.mark.parametrize("name", NEW)
def test_frozen_weights_stay_under_a_constraint(tmp_path, name):
    rates = [{"column": 2, "neuron": 0, "input": None, "scale": 1, "frozen": True}]
    run = Run(tmp_path, net=WIDE, train={"optimizer": name, "lr": 0.01, "weight_constraint": "singular", "temperature": 1.0, "rates": rates}, steps=12)
    now, first = _net(run).hidden[0].weight.detach(), _original(run)["hidden.0.weight"]
    assert torch.equal(now[0], first[0]) and not torch.equal(now[1:], first[1:])


@pytest.mark.parametrize("constraint", ["none", "singular"])
@pytest.mark.parametrize("name", NEW)
def test_stopping_and_carrying_on_is_the_same_as_not_stopping(tmp_path, name, constraint):
    train = {"optimizer": name, "weight_constraint": constraint, "warmup": 0, "schedule": "step"}
    torch.manual_seed(3)
    whole = Run(tmp_path / "a", net=WIDE, train=train, steps=1)
    _train(whole, 29)
    torch.manual_seed(3)
    parts = Run(tmp_path / "b", net=WIDE, train=train, steps=1)
    _train(parts, 9)
    path = tmp_path / "saved.cppn"  # and through a file
    parts.session.save(path)
    again = Session(torch.device("cpu"), tmp_path / "work2", tmp_path / "home2", seed=4)
    again.open(path)
    parts.session = again
    _train(parts, 20)
    for (key, a), b in zip(_net(whole).state_dict().items(), _net(parts).state_dict().values()):
        assert torch.allclose(a, b, atol=1e-6), key


def test_an_optimiser_changed_under_way_climbs_back_to_the_rate(tmp_path):
    run = Run(tmp_path, train={"warmup": 0, "schedule": "step", "lr": 0.01})
    trainer = _train(run, 1, optimizer="muon")
    assert trainer.lr == pytest.approx(0.01 / EASE)
    assert _train(run, EASE).lr == pytest.approx(0.01)
    assert _train(run, 1).lr == pytest.approx(0.01)  # carrying on with the same one does not ease again


def test_a_constraint_turned_on_under_way_comes_in_gradually(tmp_path):
    run = Run(tmp_path, net=WIDE, train={"lr": 0.02, "warmup": 0, "schedule": "step"}, steps=60)
    first = _values(_original(run)["hidden.0.weight"])
    gap = lambda: (_values(_net(run).hidden[0].weight) - first).abs().max().item()
    free = gap()
    _train(run, 10, weight_constraint="singular", lr=1e-6)
    early = gap()
    _train(run, 110)
    assert early > 0.3 * free and gap() < 0.01 * float(first[0])


def test_a_smoothed_picture_holds_the_constraint_too(tmp_path):
    run = Run(tmp_path, net=WIDE, train={"optimizer": "muon", "lr": 0.02, "warmup": 0, "ema": 0.9, "weight_constraint": "singular"}, steps=30)
    for key, p in constrain.matrices(_net(run)):  # what is shown is an average of weights, which alone would shrink
        first = _values(_original(run)[key])
        assert torch.allclose(_values(p), first, atol=2e-3 * float(first[0])), key


def test_momentum_reaches_a_running_optimiser(tmp_path):
    run = Run(tmp_path, train={"adam_momentum": 0.5})
    assert run.trainer._opt.param_groups[0]["betas"][0] == 0.5
    assert _train(run, 1, optimizer="sgd", sgd_momentum=0.8)._opt.param_groups[0]["momentum"] == 0.8


def test_only_a_project_that_uses_them_needs_the_new_version(tmp_path):
    run = Run(tmp_path)
    s = run.session
    old = json.loads(doc_to_json(s.doc))
    assert old["schema"] < 15 and "temperature" not in old["layers"][0]["train"]
    for props in ({"optimizer": "madam"}, {"optimizer": "sgd", "sgd_momentum": 0.5}, {"sgd_momentum": 0.0, "weight_constraint": "singular"}):
        s.apply({"op": "set_train", "id": run.layer_id, "props": props})
        text = doc_to_json(s.doc)
        assert json.loads(text)["schema"] == 15
        assert doc_from_json(text) == s.doc
    s.apply({"op": "set_train", "id": run.layer_id, "props": {"optimizer": "adam", "weight_constraint": "none"}})
    assert json.loads(doc_to_json(s.doc))["schema"] == old["schema"]


@pytest.mark.parametrize("props", [{"optimizer": "lbfgs"}, {"muon_momentum": 1.0}, {"temperature": -1}, {"weight_constraint": "histogram"}, {"constraint_strength": 1.5}], ids=str)
def test_bad_settings_are_refused(tmp_path, props):
    run = Run(tmp_path)
    with pytest.raises(Exception, match="training"):
        run.session.apply({"op": "set_train", "id": run.layer_id, "props": props})
