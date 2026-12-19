"""Fourier features as in Tancik et al.: one shared set of waves, cos and sin of the same projection,
the scale read as cycles across the canvas. "classic" keeps the old features so old seeds look the same."""

import math

import pytest
import torch

from cppn_studio.document.model import NetworkSpec
import json

from cppn_studio.document.serialize import DocumentError, doc_from_json, doc_to_json, validate
from cppn_studio.net.cppn import FOURIER_MODES, SPAN, build_network, n_inputs, seeded_z, shape_signature
from cppn_studio.train.trainer import slow_parameters

NEW = [m for m in FOURIER_MODES if m != "classic"]


def _spec(mode, **kw):
    return NetworkSpec(**{"widths": [16, 8], "z_dim": 4, "fourier": True, "fourier_dim": 64, "fourier_scale": 3.0, "fourier_mode": mode, **kw})


def test_classic_is_the_default_and_keeps_its_parameters():
    assert NetworkSpec().fourier_mode == "classic"
    net = build_network(_spec("classic"), "cpu")
    assert hasattr(net, "amp") and not hasattr(net, "waves")


@pytest.mark.parametrize("mode", NEW)
def test_new_modes_pair_cos_and_sin_on_one_set_of_waves(mode):
    spec = _spec(mode)
    net = build_network(spec, "cpu")
    assert net.waves.shape == (64, n_inputs(spec)) and net.waves.requires_grad
    assert not hasattr(net, "amp") and not hasattr(net, "proj")
    x = torch.rand(50, n_inputs(spec)) * 4 - 2
    with torch.no_grad():
        f = net.features(x)
        assert f.shape == (50, 128)
        assert torch.allclose(f[:, :64] ** 2 + f[:, 64:] ** 2, torch.ones(50, 64), atol=1e-5)
        assert torch.allclose(f[:, :64], torch.cos(2 * math.pi * x @ net.waves.T), atol=1e-5)
        out = net(x, torch.tensor(seeded_z(0, 4)))
    assert out.shape == (50, 3) and torch.isfinite(out).all()


def test_gaussian_scale_is_linear_and_reads_as_cycles_across_the_canvas():
    a = build_network(_spec("gaussian", fourier_dim=512), "cpu").waves.detach()
    b = build_network(_spec("gaussian", fourier_dim=512, fourier_scale=6.0), "cpu").waves.detach()
    assert torch.allclose(b, 2 * a)
    cycles = a * SPAN  # cycles across the canvas's span of coordinates
    assert abs(float(cycles.std()) - 3.0) < 0.3


def test_uniform_stays_in_its_box():
    w = build_network(_spec("uniform", fourier_dim=512), "cpu").waves.detach() * SPAN
    assert float(w.abs().max()) <= 3.0 * math.sqrt(3) + 1e-5
    assert abs(float(w.std()) - 3.0) < 0.3


def test_grid_waves_run_along_one_input_each_log_spaced_up_to_the_scale():
    w = build_network(_spec("grid", fourier_scale=8.0), "cpu").waves.detach() * SPAN
    assert ((w != 0).sum(dim=1) == 1).all()
    mags = w.abs().sum(dim=1)
    assert float(mags.min()) == pytest.approx(1.0) and float(mags.max()) == pytest.approx(8.0)


def test_octaves_point_every_way_with_radii_from_one_cycle_to_the_scale():
    w = build_network(_spec("octaves", fourier_dim=512, fourier_scale=16.0), "cpu").waves.detach() * SPAN
    r = w.norm(dim=1)
    assert float(r.min()) >= 1.0 - 1e-5 and float(r.max()) <= 16.0 + 1e-4
    assert float(r.log2().std()) > 0.8  # spread across the octaves, not bunched at one size
    assert ((w != 0).sum(dim=1) > 1).float().mean() > 0.9  # not along the axes


def test_the_mode_changes_the_starting_weights_and_the_signature():
    assert shape_signature(_spec("gaussian")) != shape_signature(_spec("uniform"))


def test_the_waves_learn_with_the_slow_group():
    net = build_network(_spec("gaussian"), "cpu")
    assert any(p is net.waves for p in slow_parameters(net))


def test_an_unknown_mode_is_refused_and_a_known_one_round_trips():
    from cppn_studio.document.model import Canvas, CPPNLayer, Document, new_id

    doc = Document(canvas=Canvas(100, 50), layers=[CPPNLayer(id=new_id(), name="c", net=_spec("octaves"), z=[0.0] * 4)])
    validate(doc)
    assert doc_from_json(doc_to_json(doc)).layers[0].net.fourier_mode == "octaves"
    data = json.loads(doc_to_json(doc))
    del data["layers"][0]["net"]["fourier_mode"]
    assert doc_from_json(json.dumps(data)).layers[0].net.fourier_mode == "classic"  # files from before it
    doc.layers[0].net.fourier_mode = "wobbly"
    with pytest.raises(DocumentError, match="fourier_mode"):
        validate(doc)


# ---- coarse to fine: the finer waves fade in over the first steps (BARF) ----

from cppn_studio.net.cppn import fourier_window  # noqa: E402
from test_train_schedule import session  # noqa: E402,F401  (the fixture)
from test_training import _steps  # noqa: E402


def test_the_window_opens_from_the_coarsest_waves_to_all_of_them():
    net = build_network(_spec("gaussian", fourier_dim=256), "cpu")
    assert torch.equal(net.band, torch.ones(256))  # no annealing: every wave in full
    size = net.waves.detach().norm(dim=1)
    order = size.argsort()
    start = fourier_window(net.waves, 0.0)
    assert start[order[0]] == 1 and start[order[-1]] == 0
    assert (start[order].diff() <= 1e-6).all()  # finer waves never get more than coarser ones
    half = fourier_window(net.waves, 0.5)
    assert (half >= start).all() and half.sum() > start.sum()
    assert torch.equal(fourier_window(net.waves, 1.0), torch.ones(256))


def test_the_window_scales_the_features_the_render_sees():
    net = build_network(_spec("gaussian"), "cpu")
    x = torch.rand(10, 3) * 4 - 2
    net.band.copy_(fourier_window(net.waves, 0.0))
    with torch.no_grad():
        f = net.features(x)
    off = net.band == 0
    assert (f[:, :64][:, off] == 0).all() and (f[:, 64:][:, off] == 0).all()


def test_training_anneals_the_waves_and_ends_with_all_of_them(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_net", "id": layer, "props": {"fourier": True, "fourier_mode": "octaves", "fourier_dim": 16, "activation": "tanh"}})
    session.apply({"op": "set_train", "id": layer, "props": {"fourier_anneal": 1000}})
    session.train_start(layer)
    _steps(session, 2)
    net = session.ctx.nets.get(session.doc.layers[0])
    assert float(net.band.min()) == 0 and float(net.band.max()) == 1
    session.apply({"op": "set_train", "id": layer, "props": {"fourier_anneal": 0}})
    _steps(session, 1)
    assert torch.equal(net.band, torch.ones(16))
    session.train_stop()


def test_annealing_must_be_a_whole_number_of_steps():
    from cppn_studio.document.model import TrainSpec

    doc = _anneal_doc(TrainSpec(fourier_anneal=-5))
    with pytest.raises(DocumentError, match="anneal"):
        validate(doc)
    assert TrainSpec().fourier_anneal == 0


def _anneal_doc(train):
    from cppn_studio.document.model import Canvas, CPPNLayer, Document, new_id

    return Document(canvas=Canvas(100, 50), layers=[CPPNLayer(id=new_id(), name="c", net=_spec("gaussian"), z=[0.0] * 4, train=train)])
