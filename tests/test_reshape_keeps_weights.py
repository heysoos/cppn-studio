"""Reshaping a trained network keeps what it learnt: the weights that still fit are carried over,
and what is new starts out of the way, so the picture barely moves. Only a new seed or new
starting settings (activation, init, frequencies) start it again."""

import pytest
import torch

from cppn_studio.app.session import Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.net.coords import canvas_region


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [32, 16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _image(session):
    return composite_region(session.doc, canvas_region(session.doc.canvas, 60, 40), session.ctx)


def _train(session):
    """Weights no seed can reproduce, as training leaves them."""
    layer = session.doc.layers[0]
    with torch.no_grad():
        for p in session.ctx.nets.get(layer).parameters():
            p.add_(0.05 * torch.randn_like(p))
    layer.trained_steps = 40
    return {k: v.detach().clone() for k, v in session.ctx.nets.get(layer).state_dict().items()}


def _set(session, **props):
    session.apply({"op": "set_net", "id": session.doc.layers[0].id, "props": props})
    return session.ctx.nets.get(session.doc.layers[0]).state_dict()


def test_adding_a_layer_keeps_every_trained_weight(session):
    before = _train(session)
    after = _set(session, widths=[32, 16, 8, 8])
    for key, value in before.items():
        assert torch.equal(after[key], value), key
    assert session.doc.layers[0].trained_steps == 40


def test_an_added_layer_starts_as_a_pass_through(session):
    _train(session)
    after = _set(session, widths=[32, 16, 8, 8])
    assert torch.equal(after["hidden.2.weight"], torch.eye(8))
    assert torch.equal(after["hidden.2.bias"], torch.zeros(8))


def test_widening_keeps_the_picture(session):
    _train(session)
    before = _image(session)
    after = _set(session, widths=[32, 16, 12])
    assert (_image(session) - before).abs().max() <= 1e-5
    assert after["hidden.1.weight"][8:].abs().sum() > 0  # the new neurons still have somewhere to start


def test_a_bigger_latent_keeps_the_picture(session):
    _train(session)
    before = _image(session)
    _set(session, z_dim=6)
    assert (_image(session) - before).abs().max() <= 1e-5


def test_removing_a_layer_keeps_the_weights_that_fit(session):
    before = _train(session)
    after = _set(session, widths=[32, 16])
    assert torch.equal(after["hidden.0.weight"], before["hidden.0.weight"])
    assert torch.equal(after["inp.weight"], before["inp.weight"])


def test_a_new_seed_still_starts_again(session):
    before = _train(session)
    session.apply({"op": "reseed", "id": session.doc.layers[0].id, "seed": 99})
    after = session.ctx.nets.get(session.doc.layers[0]).state_dict()
    assert not torch.equal(after["readout.weight"], before["readout.weight"])
    assert session.doc.layers[0].trained_steps == 0


def test_a_new_activation_still_starts_again(session):
    before = _train(session)
    after = _set(session, activation="sine")
    assert "readout.weight" not in after or after["readout.weight"].shape != before["readout.weight"].shape or not torch.equal(after["readout.weight"], before["readout.weight"])
    assert session.doc.layers[0].trained_steps == 0


def test_an_untrained_layer_is_still_made_from_its_seed(session):
    from cppn_studio.net.cppn import build_network

    after = _set(session, widths=[32, 16, 8, 8])
    fresh = build_network(session.doc.layers[0].net, "cpu").state_dict()
    assert all(torch.equal(after[k].cpu(), fresh[k]) for k in fresh)


def test_undo_puts_the_old_shape_and_weights_back(session):
    before = _train(session)
    _set(session, widths=[32, 16, 8, 8])
    assert session.undo()
    now = session.ctx.nets.get(session.doc.layers[0]).state_dict()
    assert all(torch.equal(now[k], before[k]) for k in before)


def _net(session, **props):
    session.apply({"op": "set_net", "id": session.doc.layers[0].id, "props": props})
    session.new_history()


def test_removing_an_input_keeps_each_other_inputs_weights(session):
    _net(session, inputs=["x", "y", "r"])
    before = _train(session)
    after = _set(session, inputs=["y", "r"])
    assert torch.equal(after["inp.weight"], before["inp.weight"][:, 1:])


@pytest.mark.parametrize("activation", ["sine", "mfn"])
def test_adding_an_input_keeps_the_latent_columns(session, activation):
    _net(session, activation=activation, inputs=["x", "y", "r"])
    _train(session)
    before = _image(session)
    _set(session, inputs=["x", "y", "r", "x*y"])
    assert (_image(session) - before).abs().max() <= 1e-5


@pytest.mark.parametrize("mode", ["classic", "gaussian"])
def test_more_fourier_features_keep_the_picture(session, mode):
    _net(session, fourier=True, fourier_mode=mode, fourier_dim=8)
    _train(session)
    before = _image(session)
    _set(session, fourier_dim=12)
    # a wider matrix product sums in a different order on some BLAS builds (2e-4 on Linux CI):
    # a quarter of one 8-bit level, invisible
    assert (_image(session) - before).abs().max() <= 1e-3


def test_a_bigger_latent_keeps_edited_latent_values(session):
    layer = session.doc.layers[0]
    session.apply({"op": "set_z", "id": layer.id, "z": [0.9, -0.7, 0.3, 0.5]})
    _train(session)
    before = _image(session)
    _set(session, z_dim=6)
    assert session.doc.layers[0].z[:4] == [0.9, -0.7, 0.3, 0.5]
    assert (_image(session) - before).abs().max() <= 1e-5
