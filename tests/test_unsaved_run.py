"""A run is unsaved work from its first step: the question before the document is replaced, the title's
dot and autosave all read `dirty`. Saving part way through keeps the run as far as it has got."""

import io
import json
import time

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import cppn_studio.train.trainer as T
from cppn_studio.app.server import create_app
from cppn_studio.app.session import Session


def _png():
    y, x = np.mgrid[0:64, 0:64] / 64
    buf = io.BytesIO()
    Image.fromarray((np.stack([x, y, 1 - x], -1) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _session(device, tmp_path, name="a", **train):
    s = Session(device, tmp_path / name / "work", tmp_path / name / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [16, 8], "z_dim": 2}})
    asset = s.import_asset(_png(), "target.png")["id"]
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "warmup": 0, **train, "objectives": [{"id": "img", "kind": "image", "asset": asset}]}})
    s.save(tmp_path / f"{name}.cppn")
    s.new_history()
    return s, layer


@pytest.fixture
def run(device, tmp_path):
    return _session(device, tmp_path)


def _steps(s, n):
    s.train_run(60.0, until_step=s.trainer.step + n)


def _weights(s):
    return {k: v.detach().cpu().clone() for k, v in s.ctx.nets.get(s.doc.layers[0]).state_dict().items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_a_run_is_unsaved_from_its_first_step_not_from_the_start(run):
    s, layer = run
    s.train_start(layer)
    assert not s.dirty and s.autosave() is None
    s.train_run(60.0, until_step=0)  # a slice that took no step
    assert not s.dirty
    _steps(s, 1)
    assert s.dirty and s.state()["project"]["dirty"] and s.trainer.status == "running"
    s.train_stop()
    assert s.dirty


def test_carrying_on_a_saved_run_is_unsaved_again(run, tmp_path):
    s, layer = run
    s.train_start(layer)
    _steps(s, 2)
    s.train_stop()
    s.save()
    s.train_start(layer)
    assert not s.dirty
    _steps(s, 1)
    assert s.dirty
    s.save()  # part way through
    assert not s.dirty
    s.train_pause()
    s.save()
    s.train_resume()
    assert not s.dirty
    _steps(s, 1)
    assert s.dirty


def test_a_new_document_is_not_marked_by_the_run_it_ended(run, monkeypatch):
    """Something let through during a heavy step may replace the document."""
    s, layer = run
    s.train_start(layer)
    real = s.trainer.run

    def replaced(*args):
        result = real(*args)
        s.new(100, 100, 72)
        return result

    monkeypatch.setattr(s.trainer, "run", replaced)
    s.train_run(0.0)
    assert not s.dirty


@pytest.mark.parametrize("kept", ["autosave", "save"])
def test_what_is_written_during_a_run_is_the_run_so_far(run, tmp_path, device, kept):
    s, layer = run
    s.train_start(layer)
    _steps(s, 5)
    doc, undo = s.state()["doc"], s.state()["undo"]
    made = _weights(s)
    path = getattr(s, kept)()
    assert s.state()["doc"] == doc and s.state()["undo"] == undo and _same(_weights(s), made)  # nothing of it shows here
    assert s.ctx.nets.marks(layer) == {}
    _steps(s, 3)

    if kept == "autosave":
        again = Session(device, tmp_path / "work2", s.home)  # as after a crash
        again.recover(True)
        assert again.dirty
    else:
        again = Session(device, tmp_path / "work2", tmp_path / "home2")
        again.open(path)
    back = again.doc.layers[0]
    assert _same(_weights(again), made)
    assert back.trained_steps == 5 and again.state()["trainStates"] == {layer: 5}
    assert _same(again.ctx.nets.mark(back, "trained"), made)
    again.train_start(layer)
    assert again.trainer.step == 5
    _steps(again, 1)


def test_autosave_does_not_change_the_run(device, tmp_path):
    ends = []
    for name, save in (("a", False), ("b", True)):
        s, layer = _session(device, tmp_path, name, ema=0.9)
        torch.manual_seed(0)
        s.train_start(s.doc.layers[0].id)
        for _ in range(4):
            _steps(s, 3)
            if save:
                assert s.autosave() is not None
        s.train_stop()
        ends.append((_weights(s), [row[1] for row in s.trainer.history]))
    assert ends[0][1] == ends[1][1] and _same(ends[0][0], ends[1][0])


def test_an_autosave_let_through_inside_a_heavy_step_writes_the_picture_shown(device, tmp_path, monkeypatch):
    """With the weights averaged, the network holds the raw ones while a step is worked out."""
    monkeypatch.setattr(T, "chunk_points", lambda spec: 1000)
    s, layer = _session(device, tmp_path, ema=0.9)
    s.train_start(layer)
    _steps(s, 6)
    shown = _weights(s)
    monkeypatch.setattr(T, "room", lambda device: T.step_floor(s.doc, s.doc.layers[0], 64) + 1)
    paths = []

    def between():
        inside = _weights(s)
        assert not _same(inside, shown)
        paths.append(s.autosave())
        assert _same(_weights(s), inside)  # put back for the step
        return True

    s.train_run(60.0, between=between)
    assert len(paths) == 1
    again = Session(device, tmp_path / "work2", s.home)
    again.recover(True)
    assert _same(_weights(again), shown)


def test_undoing_the_run_is_an_edit_like_any_other_undo(run):
    s, layer = run
    before = _weights(s)
    s.train_start(layer)
    _steps(s, 2)
    s.undo()
    assert _same(_weights(s), before) and s.dirty
    s.save()
    s.train_start(layer)
    s.train_stop()  # no step was taken
    assert not s.dirty and not s.state()["undo"]["canUndo"]


def test_the_window_is_told_when_the_run_makes_the_project_unsaved(run):
    s, layer = run

    def until(ws, wanted):
        end = time.time() + 60
        while time.time() < end:
            msg = ws.receive()
            if msg.get("text"):
                got = json.loads(msg["text"])
                if wanted(got):
                    return got
        raise AssertionError("not told")

    dirty = lambda is_: lambda m: m["type"] == "state" and m["project"]["dirty"] is is_  # noqa: E731
    with TestClient(create_app(s, None), base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        until(ws, dirty(False))
        ws.send_json({"type": "train", "action": "start", "layer": layer})
        assert until(ws, dirty(True))["undo"]["canUndo"] is False  # while it runs
        ws.send_json({"type": "save"})
        until(ws, dirty(False))
        assert until(ws, dirty(True))["undo"]["canUndo"] is False
        ws.send_json({"type": "train", "action": "stop"})
        until(ws, lambda m: m["type"] == "state" and m["undo"]["canUndo"])
