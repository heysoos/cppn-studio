"""Item 18, the rest: absolute (Charbonnier) and multi-scale errors, and averaged weights (EMA)."""

import pytest
import torch

from cppn_studio.app.session import CommandError
from cppn_studio.document.model import Objective
from cppn_studio.train import losses as L
from cppn_studio.train.trainer import pointwise

from test_training import session  # noqa: F401  (the fixture: a small layer with an image goal)


def test_absolute_errors_grow_in_step_with_the_difference():
    target = torch.zeros(8, 8, 3)
    small, big = torch.full((8, 8, 3), 0.1), torch.full((8, 8, 3), 0.4)
    sq = L.image_loss(big, target) / L.image_loss(small, target)
    ab = L.image_loss(big, target, error="absolute") / L.image_loss(small, target, error="absolute")
    assert sq == pytest.approx(16, rel=1e-3) and ab == pytest.approx(4, rel=0.02)
    assert L.image_loss(target, target, error="absolute") < 1e-3


def test_more_scales_also_compare_blurred_copies():
    noise = torch.rand(32, 32, 3, generator=torch.Generator().manual_seed(0))
    grey = torch.full((32, 32, 3), float(noise.mean()))
    # fine noise against its own mean: big at full size, small once blurred, so more scales lower it
    assert L.image_loss(noise, grey, scales=3) < L.image_loss(noise, grey)
    assert L.image_loss(noise, noise, scales=3) < 1e-6


def test_multi_scale_goals_need_the_even_grid():
    assert pointwise(Objective(id="a", kind="image"))
    assert not pointwise(Objective(id="a", kind="image", scales=2))


@pytest.mark.parametrize("bad", [{"error": "cubic"}, {"scales": 0}, {"scales": 5}])
def test_bad_errors_and_scales_are_refused(session, bad):  # noqa: F811
    layer = session.doc.layers[0]
    o = dict(vars(layer.train.objectives[0]), **bad)
    with pytest.raises(CommandError):
        session.apply({"op": "set_train", "id": layer.id, "props": {"objectives": [o]}})


@pytest.mark.parametrize("ema", [-0.1, 1.0])
def test_bad_smoothing_is_refused(session, ema):  # noqa: F811
    with pytest.raises(CommandError):
        session.apply({"op": "set_train", "id": session.doc.layers[0].id, "props": {"ema": ema}})


def _weights(session):  # noqa: F811
    net = session.ctx.nets.get(session.doc.layers[0])
    return torch.cat([p.detach().flatten().clone() for p in net.parameters()])


def _train(session, steps, **props):  # noqa: F811
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.02, **props}})
    session.train_start(layer)
    while session.trainer.step < steps:
        session.train_run(0.05, until_step=steps)
    session.train_stop()
    return _weights(session)


def test_smoothing_keeps_the_average_of_the_weights_not_the_last(session):  # noqa: F811
    start = _weights(session)
    raw = _train(session, 20)
    session.undo()
    assert torch.allclose(_weights(session), start)
    smooth = _train(session, 20, ema=0.9)
    # the average lags behind: it has moved from the start, less far than the raw weights did
    assert 0 < (smooth - start).norm() < (raw - start).norm()


def test_smoothed_previews_show_the_average_while_training(session):  # noqa: F811
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.02, "ema": 0.9}})
    start = _weights(session)
    session.train_start(layer)
    session.train_run(0.05, until_step=5)
    shown = _weights(session)  # between slices the network holds what previews draw
    session.train_run(0.05, until_step=10)  # training carries on from the raw weights, not the average
    assert session.trainer.step == 10 and not torch.allclose(shown, start)
    session.train_stop()
