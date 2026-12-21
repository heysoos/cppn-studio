"""Starting weights: how a tanh network's weights are drawn from its seed. "classic" keeps the old
draws, so old seeds keep their pictures; the others scale by fan-in with a weight scale σw and a
bias scale σb, and draw normal, orthogonal, Student-t or sparse."""

import hashlib
import json
import sys

import pytest
import torch

from cppn_studio.document.model import NetworkSpec
from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, validate
from cppn_studio.factory import random_document
from cppn_studio.net.cppn import INITS, build_network, shape_signature

SCHEMES = [s for s in INITS if s != "classic"]


def _fingerprint(net) -> str:
    h = hashlib.sha256()
    for k, v in sorted(net.state_dict().items()):
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()[:16]


# Fourier draws use randn on tensors of 16+ values, which PyTorch fills with a vectorized routine whose
# last-bit rounding differs between its Windows and Linux builds. The hashes were recorded on Windows.
_WINDOWS_ONLY = pytest.mark.skipif(sys.platform != "win32", reason="randn rounds differently per platform build")


@pytest.mark.parametrize(
    "kw, expected",
    [
        ({}, "fe91cf7d43935cb2"),
        pytest.param({"fourier": True}, "54d6b810be2a1fbd", marks=_WINDOWS_ONLY),
        pytest.param({"fourier": True, "fourier_mode": "gaussian"}, "ae4b6763cb5267c9", marks=_WINDOWS_ONLY),
    ],
)
def test_classic_draws_exactly_what_it_always_did(kw, expected):
    spec = NetworkSpec(widths=[16, 8, 3], z_dim=4, seed=7, **kw)
    assert spec.init == "classic"
    assert _fingerprint(build_network(spec, "cpu")) == expected


def _spec(init, **kw):
    return NetworkSpec(**{"widths": [64, 64, 64, 3], "z_dim": 4, "seed": 3, "init": init, **kw})


@pytest.mark.parametrize("init", SCHEMES)
def test_each_scheme_is_seeded_and_differs_from_classic(init):
    a, b = build_network(_spec(init), "cpu"), build_network(_spec(init), "cpu")
    assert _fingerprint(a) == _fingerprint(b)
    assert _fingerprint(a) != _fingerprint(build_network(_spec("classic"), "cpu"))
    assert _fingerprint(a) != _fingerprint(build_network(_spec(init, seed=4), "cpu"))


@pytest.mark.parametrize("init", ["normal", "orthogonal"])
def test_weight_scale_sets_the_spread_by_fan_in(init):
    net = build_network(_spec(init, init_weight=2.0), "cpu")
    w = net.hidden[1].weight  # 64 -> 64
    assert w.std().item() == pytest.approx(2.0 / 8, rel=0.1)
    net4 = build_network(_spec(init, init_weight=4.0), "cpu")
    assert net4.hidden[1].weight.std().item() == pytest.approx(2 * w.std().item(), rel=0.02)


def test_orthogonal_rows_are_orthogonal():
    w = build_network(_spec("orthogonal", init_weight=1.0), "cpu").hidden[1].weight
    assert torch.allclose(w @ w.T, torch.eye(64), atol=1e-4)


def test_bias_scale_sets_the_hidden_biases():
    net = build_network(_spec("normal", init_bias=0.5, widths=[256, 256, 3]), "cpu")
    assert net.hidden[0].bias.std().item() == pytest.approx(0.5, rel=0.15)
    assert build_network(_spec("normal", init_bias=0.0), "cpu").hidden[0].bias.abs().max().item() == 0


def test_sparse_keeps_k_inputs_per_neuron():
    net = build_network(_spec("sparse", init_k=3), "cpu")
    assert ((net.hidden[1].weight != 0).sum(dim=1) == 3).all()


def test_student_t_has_heavier_tails_than_normal():
    t = build_network(_spec("student_t", init_nu=2.0, widths=[256, 256, 3]), "cpu").hidden[0].weight.flatten()
    n = build_network(_spec("normal", widths=[256, 256, 3]), "cpu").hidden[0].weight.flatten()
    kurt = lambda x: (((x - x.mean()) / x.std()) ** 4).mean().item()
    assert kurt(t) > 2 * kurt(n)
    assert t.abs().max().item() <= 8 * 2.0 / 16 + 1e-6  # clamped at ±8 spreads


@pytest.mark.parametrize("init", SCHEMES)
def test_the_picture_has_contrast(init):
    net = build_network(NetworkSpec(init=init, seed=1), "cpu")
    x = torch.rand(4000, 3) * 4 - 2
    with torch.no_grad():
        out = net(x, torch.randn(16))
    assert out.std().item() > 0.05


def test_init_settings_rebuild_the_weights():
    base = _spec("normal")
    for change in ({"init": "sparse"}, {"init_weight": 3.0}, {"init_bias": 1.0}, {"init_nu": 5.0}, {"init_k": 5}):
        other = NetworkSpec(**{**base.__dict__, **change})
        assert shape_signature(other) != shape_signature(base)


def new_document(seed):
    return random_document(64, 64, 1, seed)


def test_old_files_load_as_classic():
    doc = new_document(seed=1)
    data = json.loads(doc_to_json(doc))
    for key in ("init", "init_weight", "init_bias", "init_nu", "init_k"):
        del data["layers"][0]["net"][key]
    assert doc_from_json(json.dumps(data)).layers[0].net.init == "classic"


TANH_GAIN = 5 / 3  # PyTorch's recommended gain for tanh


def test_xavier_is_the_glorot_draw_with_zero_biases():
    net = build_network(_spec("xavier", init_weight=9.0, init_bias=1.5), "cpu")  # the scales do not apply
    w = net.hidden[1].weight  # 64 -> 64
    assert w.std().item() == pytest.approx(TANH_GAIN * (2 / (64 + 64)) ** 0.5, rel=0.1)
    assert torch.count_nonzero(net.hidden[1].bias) == 0
    fan_in, fan_out = net.readout.in_features, net.readout.out_features
    assert net.readout.weight.std().item() == pytest.approx((2 / (fan_in + fan_out)) ** 0.5, rel=0.5)


def test_kaiming_is_the_he_draw_with_zero_biases():
    net = build_network(_spec("kaiming", init_weight=9.0, init_bias=1.5), "cpu")
    assert net.hidden[1].weight.std().item() == pytest.approx(TANH_GAIN / 8, rel=0.1)
    assert torch.count_nonzero(net.hidden[1].bias) == 0
    assert net.readout.weight.std().item() == pytest.approx(net.readout.in_features**-0.5, rel=0.5)


@pytest.mark.parametrize("init", ["xavier", "kaiming"])
def test_standard_draws_ignore_the_scales(init):
    assert shape_signature(_spec(init, init_weight=1.0)) == shape_signature(_spec(init, init_weight=8.0, init_bias=2.0))
