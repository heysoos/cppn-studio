"""The Learning section's gradient histogram: every run keeps a slightly time-averaged histogram of
its gradients' sizes, before and after clipping, sent with the training status."""

import io
import math

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import Session
from cppn_studio.train import trainer as T


def _target_png():
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random((48, 48, 3)) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    lid = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": lid, "props": {"widths": [8, 6, 3], "z_dim": 2, "inputs": ["x", "y"]}})
    s.apply({"op": "set_canvas", "props": {"width_px": 120, "height_px": 80}})
    asset = s.import_asset(_target_png(), "t.png")["id"]
    s.apply({"op": "set_train", "id": lid, "props": {"resolution": 64, "warmup": 0, "objectives": [{"id": "i", "kind": "image", "asset": asset}]}})
    return s


def _mean_bin(shares):
    return sum(i * v for i, v in enumerate(shares)) / max(sum(shares), 1e-12)


def test_sizes_fall_in_their_decade_and_zeros_are_left_out():
    bins = T.grad_histogram([torch.full((10,), 1e-3), torch.zeros(5), torch.full((10,), -1e-3)])
    assert len(bins) == T.GRAD_BINS
    assert math.isclose(float(bins.sum()), 1.0, abs_tol=1e-6)
    at = int(torch.argmax(bins))
    assert T.GRAD_LO + at / T.GRAD_PER_DECADE == pytest.approx(-3, abs=1 / T.GRAD_PER_DECADE)
    assert float(bins.max()) == pytest.approx(1.0)  # the zeros counted nowhere


def test_nothing_but_zeros_is_an_empty_histogram():
    assert float(T.grad_histogram([torch.zeros(4)]).sum()) == 0


def test_no_histogram_before_the_first_step(session):
    session.train_start(session.doc.layers[0].id)
    assert session.trainer.info()["grads"] is None
    session.train_stop()


def test_a_run_reports_its_gradients_before_and_after_clipping(session):
    lid = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": lid, "props": {"clip_norm": 1e-6}})  # every step clips
    session.train_start(lid)
    session.train_run(60.0, until_step=5)
    g = session.trainer.info()["grads"]
    assert g["lo"] == T.GRAD_LO and g["perDecade"] == T.GRAD_PER_DECADE
    assert len(g["before"]) == len(g["after"]) == T.GRAD_BINS
    assert math.isclose(sum(g["before"]), 1, abs_tol=1e-3) and math.isclose(sum(g["after"]), 1, abs_tol=1e-3)
    assert _mean_bin(g["after"]) < _mean_bin(g["before"]) - 2  # clipped far below where they were
    assert g["clipped"] == pytest.approx(1.0) and g["clip"] is True
    session.train_stop()
    assert session.trainer.info()["grads"] == g  # the last one stays after the run stops


def test_without_clipping_before_and_after_are_the_same(session):
    lid = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": lid, "props": {"clip_norm": 0}})
    session.train_start(lid)
    session.train_run(60.0, until_step=3)
    g = session.trainer.info()["grads"]
    assert g["before"] == g["after"] and g["clipped"] == 0 and g["clip"] is False
    session.train_stop()


def test_equalised_gradients_differ_after_even_when_nothing_is_clipped(session):
    lid = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": lid, "props": {"clip_norm": 1e6, "grad_norm": True}})
    session.train_start(lid)
    session.train_run(60.0, until_step=3)
    g = session.trainer.info()["grads"]
    assert g["clipped"] == 0 and g["clip"] is True
    assert g["before"] != g["after"]  # equalising rescaled them
    session.train_stop()
