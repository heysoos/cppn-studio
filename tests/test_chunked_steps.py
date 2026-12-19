"""A heavy training step is worked through in chunks: the same result, a bounded amount of memory
at once, and room between the chunks for edits and for drawing."""

import io
import random
import threading

import numpy as np
import pytest
import torch
from PIL import Image

from cppn_studio.app.session import Session
from cppn_studio.app.worker import BACKGROUND, FAST, RENDER, Worker
from cppn_studio.document.model import NetworkSpec
from cppn_studio.train import trainer as T


def _png(w=120, h=80):
    y, x = np.mgrid[0:h, 0:w]
    arr = np.stack([x * 255 // w, y * 255 // h, (x * 7 + y * 3) % 255], -1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _session(device, tmp_path, name, **props):
    s = Session(device, tmp_path / name / "work", tmp_path / name / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [32, 16], "z_dim": 4}})
    asset = s.import_asset(_png(), "target.png")["id"]
    objectives = [{"id": "pixels", "kind": "image", "asset": asset}, {"id": "structure", "kind": "image", "asset": asset, "metric": "ssim"}, {"id": "weights", "kind": "anchor", "weight": 0.1}]
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "warmup": 0, "objectives": objectives, **props}})
    return s, layer


def _weights(s):
    return torch.cat([p.detach().flatten() for p in s.ctx.nets.get(s.doc.layers[0]).parameters()])


def _tight(s):
    """A card with room for a step in chunks and no more, as when it is nearly full."""
    return lambda device: T.step_floor(s.doc, s.doc.layers[0], s.doc.layers[0].train.resolution)


def _run(s, layer, steps, between=None):
    torch.manual_seed(0)
    random.seed(0)
    s.train_start(layer)
    s.train_run(60.0, until_step=steps, between=between)
    assert s.trainer.message is None, s.trainer.message


def test_a_chunk_holds_about_a_fixed_amount_of_memory_whatever_the_network():
    small, large = NetworkSpec(seed=1, widths=[32, 16]), NetworkSpec(seed=1, widths=[512] * 6)
    assert T.chunk_points(small) > T.chunk_points(large) >= 4096
    assert T.chunk_points(large) * 8 * sum(large.widths) <= T.CHUNK_BYTES


@pytest.mark.parametrize("props", [{}, {"sampling": "scatter", "points": 3000}, {"sampling": "patches", "patches": 4, "patch_size": 32}, {"coord_noise": 0.5, "z_noise": 0.1}])
def test_a_step_worked_through_in_chunks_trains_the_same(tmp_path, monkeypatch, props):
    # On the processor, where a run repeats itself exactly: on a graphics card scattered training
    # differs a little from one run to the next, chunks or no chunks, which would hide a real fault.
    device = torch.device("cpu")
    whole, _ = _session(device, tmp_path, "whole", **props)
    start = _weights(whole).clone()
    _run(whole, whole.doc.layers[0].id, 6)
    monkeypatch.setattr(T, "chunk_points", lambda spec: 700)  # every block of a step is now many chunks
    chunked, _ = _session(device, tmp_path, "chunked", **props)
    monkeypatch.setattr(T, "room", _tight(chunked))
    _run(chunked, chunked.doc.layers[0].id, 6)
    # the same up to rounding: a chunk left out, or counted twice, would be far outside this
    assert chunked.trainer.last["total"] == pytest.approx(whole.trainer.last["total"], rel=1e-5)
    assert torch.allclose(_weights(chunked), _weights(whole), atol=1e-5)
    assert float((_weights(whole) - start).abs().max()) > 1e-3  # and it did train


def test_in_chunks_the_network_never_sees_more_than_a_chunk_with_gradients(device, tmp_path, monkeypatch):
    seen = []
    s, layer = _session(device, tmp_path, "a", sampling="scatter", points=5000)
    net = s.ctx.nets.get(s.doc.layers[0])
    real = net.forward

    def spy(inputs, z):
        if torch.is_grad_enabled():
            seen.append(inputs.shape[0])
        return real(inputs, z)

    monkeypatch.setattr(net, "forward", spy)
    monkeypatch.setattr(T, "chunk_points", lambda spec: 1000)
    monkeypatch.setattr(T, "room", _tight(s))
    _run(s, layer, 2)
    assert seen and max(seen) <= 1000


def test_a_heavy_step_that_fits_in_memory_is_taken_whole_which_is_faster(device, tmp_path, monkeypatch):
    seen, asked = [], []
    s, layer = _session(device, tmp_path, "a", sampling="scatter", points=5000)
    net = s.ctx.nets.get(s.doc.layers[0])
    real = net.forward

    def spy(inputs, z):
        if torch.is_grad_enabled():
            seen.append(inputs.shape[0])
        return real(inputs, z)

    monkeypatch.setattr(net, "forward", spy)
    monkeypatch.setattr(T, "chunk_points", lambda spec: 1000)
    monkeypatch.setattr(T, "room", lambda device: 1 << 40)  # plenty: chunks would only cost a second pass
    _run(s, layer, 2, between=lambda: asked.append(1) or False)
    assert 5000 in seen and asked == []
    monkeypatch.setattr(T, "room", _tight(s))  # not enough for the grid as well
    seen.clear()
    s.train_run(60.0, until_step=4)
    assert seen and max(seen) <= 1000


def test_a_small_step_is_not_split_and_asks_nobody(device, tmp_path):
    asked = []
    s, layer = _session(device, tmp_path, "a")
    _run(s, layer, 3, between=lambda: asked.append(1) or False)
    assert asked == [] and s.trainer.step == 3


def test_a_heavy_step_gives_way_when_asked_and_leaves_the_layer_as_it_was(device, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "chunk_points", lambda spec: 700)
    s, layer = _session(device, tmp_path, "a")
    monkeypatch.setattr(T, "room", _tight(s))
    _run(s, layer, 2)
    before, calls = _weights(s).clone(), []

    def between():
        calls.append(1)
        return len(calls) == 3  # an edit turns up part of the way through the step

    result = s.train_run(60.0, until_step=10, between=between)
    assert result["steps"] == 0 and s.trainer.step == 2 and s.trainer.status == "running"
    assert torch.equal(_weights(s), before)
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in s.ctx.nets.get(s.doc.layers[0]).parameters())
    s.train_run(60.0, until_step=4)  # and it carries on afterwards
    assert s.trainer.step == 4 and not torch.equal(_weights(s), before)


def test_a_running_job_can_let_quick_jobs_and_renders_through_but_not_background_work():
    worker, ran, done = Worker("test-worker"), [], threading.Event()

    def job():
        worker.submit(lambda: ran.append("fast"), priority=FAST)
        worker.submit(lambda: ran.append("render"), priority=RENDER)
        worker.submit(lambda: ran.append("background"), priority=BACKGROUND)
        worker.run_waiting()
        ran.append("job goes on")
        before = worker.commands_run
        worker.submit(lambda: ran.append("edit"), command=True)
        worker.run_waiting()  # edits are not its to run: the job has to give way to them
        ran.append(("edits run", worker.commands_run - before, "pending", worker.commands_pending))
        done.set()

    worker.submit(job, priority=BACKGROUND)
    assert done.wait(5)
    assert ran[:4] == ["fast", "render", "job goes on", ("edits run", 0, "pending", 1)]
    worker.submit(lambda: done.clear(), priority=BACKGROUND).result(5)
    assert "edit" in ran and ran.index("edit") < ran.index("background") and worker.commands_run >= 1
    worker.stop()
