"""The per-layer activations: gauss, Gabor (WIRE, real form) and FINER beside the original ones."""

import math

import pytest
import torch

from cppn_studio.document.model import Canvas, CPPNLayer, Document, NetworkSpec, new_id
from cppn_studio.document.serialize import LAYER_ACTIVATIONS, doc_from_json, doc_to_json, validate
from cppn_studio.net.cppn import _ACTS, build_network

X = torch.linspace(-3, 3, 61)


def test_every_listed_activation_has_a_function():
    assert set(LAYER_ACTIVATIONS) == set(_ACTS)
    assert {"gauss", "gabor", "finer"} <= set(LAYER_ACTIVATIONS)


def test_gauss_is_a_bell():
    assert torch.allclose(_ACTS["gauss"](X), torch.exp(-X * X))


def test_gabor_is_a_ripple_under_a_bell():
    expected = torch.cos(4.0 * X) * torch.exp(-X * X)
    assert torch.allclose(_ACTS["gabor"](X), expected, atol=1e-6)
    assert _ACTS["gabor"](torch.tensor(0.0)) == 1.0


def test_finer_is_a_sine_whose_frequency_grows_with_size():
    assert torch.allclose(_ACTS["finer"](X), torch.sin((X.abs() + 1) * X), atol=1e-6)
    assert math.isclose(_ACTS["finer"](torch.tensor(0.5)).item(), math.sin(0.75), rel_tol=1e-6)


@pytest.mark.parametrize("name", ["gauss", "gabor", "finer"])
def test_a_network_uses_the_new_activation_and_trains(name):
    spec = NetworkSpec(widths=[5, 4], activations=["none", name], inputs=["x", "y"], z_dim=3, seed=2)
    net = build_network(spec, "cpu")
    inputs, z = torch.randn(6, 2), torch.randn(3)
    h0 = inputs @ net.inp.weight.T + net.zin.weight @ z
    h1 = _ACTS[name](h0 @ net.hidden[0].weight.T + net.hidden[0].bias)
    out = net(inputs, z)
    assert torch.allclose(out, torch.sigmoid(h1 @ net.readout.weight.T), atol=1e-6)
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.hidden.parameters())


def test_documents_with_the_new_activations_validate_and_round_trip():
    net = NetworkSpec(widths=[32, 16, 8], z_dim=4, activations=["gauss", "gabor", "finer"])
    doc = Document(canvas=Canvas(100, 50), layers=[CPPNLayer(id=new_id(), name="a", net=net, z=[0.0, 0.1, 0.2, 0.3])])
    validate(doc)
    assert doc_from_json(doc_to_json(doc)).layers[0].net.activations == ["gauss", "gabor", "finer"]
