"""Video memory the engine is done with goes back to the card, for other programs to use."""

import io
import time

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.server import create_app
from cppn_studio.app.session import Session
from cppn_studio.app.worker import Worker
from cppn_studio.device import release


def _png(w=150, h=100):
    y, x = np.mgrid[0:h, 0:w]
    arr = np.stack([x * 255 // w, y * 255 // h, np.full_like(x, 128)], axis=-1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [32, 16], "z_dim": 4}})
    asset = s.import_asset(_png(), "target.png")["id"]
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "sampling": "scatter", "objectives": [{"id": "img", "kind": "image", "asset": asset}]}})
    return s


def _held(trainer) -> int:
    """Bytes of tensors the trainer keeps for its steps."""

    def size(value) -> int:
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, torch.nn.Module):
            return sum(size(p) for p in value.parameters())
        if isinstance(value, dict):
            return sum(size(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return sum(size(v) for v in value)
        return 0

    return sum(size(getattr(trainer, name)) for name in ("_targets", "_cloud", "_grid", "_focus", "_vgg")) + (size(trainer._opt.state_dict()) if trainer._opt else 0)


def test_cached_memory_goes_back_to_the_card_and_only_there_is_one(monkeypatch):
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    release(torch.device("cpu"))
    assert emptied == []
    release(torch.device("cuda"))
    assert emptied == [1]


def test_the_worker_says_once_when_it_has_gone_quiet():
    quiet = []
    worker = Worker(on_idle=lambda: quiet.append(1), idle_after=0.05)
    time.sleep(0.3)
    assert quiet == []  # nothing has run yet: there is nothing to give back
    worker.submit(lambda: None).result(5)
    time.sleep(0.4)
    assert quiet == [1]  # once for the quiet spell, not once every 0.05 s
    worker.submit(lambda: None).result(5)
    time.sleep(0.4)
    assert quiet == [1, 1]
    worker.stop()


def test_a_busy_worker_is_never_called_quiet():
    quiet = []
    worker = Worker(on_idle=lambda: quiet.append(1), idle_after=0.5)
    for _ in range(12):  # jobs a moment apart, as renders are while a slider is dragged
        worker.submit(lambda: time.sleep(0.02)).result(5)
        time.sleep(0.02)
    assert quiet == []
    worker.stop()


def test_trouble_when_quiet_does_not_stop_the_worker():
    def trouble():
        raise RuntimeError("no card")

    worker = Worker(on_idle=trouble, idle_after=0.05)
    worker.submit(lambda: None).result(5)
    time.sleep(0.3)
    assert worker.submit(lambda: "still here").result(5) == "still here"
    worker.stop()


def test_a_run_that_has_stopped_keeps_nothing_for_its_steps(session):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.train_run(60.0, until_step=3)
    trainer = session.trainer
    assert trainer.message is None, trainer.message
    assert _held(trainer) > 0
    session.train_stop()
    session.release_memory()
    assert _held(trainer) == 0
    assert trainer.info()["status"] == "stopped" and trainer.step == 3  # still there to be shown


def test_a_paused_run_keeps_what_it_needs_to_carry_on(session):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.train_run(60.0, until_step=3)
    session.train_pause()
    before = _held(session.trainer)
    session.release_memory()
    assert _held(session.trainer) == before
    session.train_resume()
    session.train_run(60.0, until_step=5)
    assert session.trainer.step == 5 and session.trainer.message is None


def test_training_carries_on_from_a_run_whose_memory_was_given_back(session):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.train_run(60.0, until_step=3)
    session.train_stop()
    kept = session.ctx.nets.training(session.doc.layers[0])
    session.release_memory()
    assert session.trainer.state()["step"] == 3  # asked again, it still says where it left off
    session.train_start(layer)
    session.train_run(60.0, until_step=5)
    assert session.trainer.step == 5 and session.trainer.message is None
    assert kept["opt"] is not None  # the optimiser's memory was kept, off the card


def test_releasing_gives_the_cards_memory_back(session, monkeypatch):
    released = []
    monkeypatch.setattr("cppn_studio.app.session.release", lambda device: released.append(device))
    session.release_memory()
    assert released == [session.device]


def test_the_app_gives_memory_back_when_the_engine_goes_quiet(session, monkeypatch):
    made = []

    class Spy(Worker):
        def __init__(self, *args, **kwargs):
            made.append(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("cppn_studio.app.server.Worker", Spy)
    create_app(session, None)
    assert made and made[0].get("on_idle") == session.release_memory
