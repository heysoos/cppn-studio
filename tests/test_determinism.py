"""Training is reproducible: the same seed and settings give the same weights and loss history, and
a run saved to a .cppn and reopened carries on as if it had never stopped (CPU, exact comparisons
unless stated)."""

import io
import random

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import Session

N, K = 24, 10
SIZE = 64


def _png():
    y, x = np.mgrid[0:SIZE, 0:SIZE] / (SIZE - 1)
    arr = np.stack([x, y, 0.8 - 0.6 * x], -1)
    buf = io.BytesIO()
    Image.fromarray((arr * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _session(tmp_path, name, seed=3, **train):
    s = Session(torch.device("cpu"), tmp_path / name / "work", tmp_path / name / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": SIZE, "height_px": SIZE}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [16, 8], "z_dim": 2}})
    s.apply({"op": "reseed", "id": layer, "seed": seed})
    asset = s.import_asset(_png(), "t.png")["id"]
    props = {"resolution": SIZE, "warmup": 0, "schedule": "step", "lr": 5e-3, **train, "objectives": [{"id": "img", "kind": "image", "asset": asset}]}
    s.apply({"op": "set_train", "id": layer, "props": props})
    return s, layer


def _run(s, layer, until, seed=0):
    torch.manual_seed(seed)
    random.seed(seed)
    s.train_start(layer)
    s.train_run(120.0, until_step=until)
    s.train_stop()


def _weights(s):
    net = s.ctx.nets.get(s.doc.layers[0])
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def _optimiser(s):
    """The optimiser's tensors as kept for the layer: {(parameter index, name): tensor}."""
    opt = s.ctx.nets.training(s.doc.layers[0])["opt"]
    kept = {(i, k): torch.as_tensor(v).clone() for i, entry in opt["state"].items() for k, v in entry.items()}
    assert {k for _, k in kept} >= {"step", "exp_avg", "exp_avg_sq"}  # Adam's state is really kept
    return kept


def _same(a, b, atol=0.0):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=0, atol=atol), k


def _losses(s):
    return [(row[0], row[1]) for row in s.trainer.history]


@pytest.mark.parametrize("train", [{}, {"sampling": "scatter", "points": 400}, {"sampling": "patches", "patches": 3, "patch_size": 16}, {"z_noise": 0.1, "coord_noise": 0.5}], ids=["grid", "scatter", "patches", "noise"])
def test_same_seed_same_settings_same_weights_and_losses(tmp_path, train):
    a, la = _session(tmp_path, "a", **train)
    b, lb = _session(tmp_path, "b", **train)
    _run(a, la, N)
    _run(b, lb, N)
    _same(_weights(a), _weights(b))  # bitwise
    assert _losses(a) == _losses(b) and len(_losses(a)) == N
    _same(_optimiser(a), _optimiser(b))


def test_a_different_network_seed_gives_a_different_result(tmp_path):
    a, la = _session(tmp_path, "a", seed=3)
    b, lb = _session(tmp_path, "b", seed=4)
    _run(a, la, 5)
    _run(b, lb, 5)
    wa, wb = _weights(a), _weights(b)
    assert any(not torch.equal(wa[k], wb[k]) for k in wa)


def test_stopping_and_starting_again_in_one_session_matches_one_run(tmp_path):
    whole, lw = _session(tmp_path, "whole")
    _run(whole, lw, N)
    split, ls = _session(tmp_path, "split")
    _run(split, ls, K)
    _run(split, ls, N)
    _same(_weights(whole), _weights(split))
    _same(_optimiser(whole), _optimiser(split))
    assert _losses(whole) == _losses(split)


def test_saving_and_reopening_mid_training_matches_one_run(tmp_path):
    """Compared: every weight (exactly), every Adam tensor (step, exp_avg, exp_avg_sq; exactly) and
    the loss history, after N steps in one go against K steps, save, reopen, N-K more."""
    whole, lw = _session(tmp_path, "whole")
    _run(whole, lw, N)

    first, lf = _session(tmp_path, "first")
    _run(first, lf, K)
    path = first.save(tmp_path / "resume.cppn")
    second = Session(torch.device("cpu"), tmp_path / "second" / "work", tmp_path / "second" / "home", seed=4)
    second.open(path)
    assert second.doc.layers[0].trained_steps == K
    _same(_weights(second), _weights(first))  # the file holds the weights exactly
    _run(second, second.doc.layers[0].id, N)
    assert second.trainer.history[0][0] <= K + 1 and second.trainer.history[-1][0] == N  # the chart carried over
    _same(_weights(whole), _weights(second))
    _same(_optimiser(whole), _optimiser(second))
    assert _losses(whole) == _losses(second)


@pytest.mark.parametrize("train", [{"warmup": 20}, {"schedule": "cosine", "max_steps": 40}], ids=["warmup", "cosine"])
def test_a_resumed_run_does_not_redo_warmup_or_restart_the_cosine(tmp_path, train):
    """By design (learning_rate in train/trainer.py): a run that carries on skips the warmup and a
    cosine counts from where the run began, so splitting a run changes the learning rates of its
    second half. Not a bug; this records that resuming matches only for a constant-rate schedule."""
    whole, lw = _session(tmp_path, "whole", **train)
    _run(whole, lw, N)
    first, lf = _session(tmp_path, "first", **train)
    _run(first, lf, K)
    second = Session(torch.device("cpu"), tmp_path / "second" / "work", tmp_path / "second" / "home", seed=4)
    second.open(first.save(tmp_path / "resume.cppn"))
    _run(second, second.doc.layers[0].id, N)
    a, b = _weights(whole), _weights(second)
    assert any(not torch.equal(a[k], b[k]) for k in a)
