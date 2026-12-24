import io
import math
import time

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from cppn_studio.app.server import create_app
from cppn_studio.app.session import CommandError, Session
from cppn_studio.composite.compositor import composite_region
from cppn_studio.document.model import Objective
from cppn_studio.net.coords import canvas_region
from cppn_studio.render.layer import render_layer
from cppn_studio.train import losses as L
from cppn_studio.train.trainer import pointwise


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _target_png(size=64):
    y, x = np.mgrid[0:size, 0:size] / size
    return _png((np.stack([x, y, 1 - x], -1) * 255).astype(np.uint8))


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [32, 16], "z_dim": 4}})
    asset = s.import_asset(_target_png(), "target.png")["id"]
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "warmup": 0, "preview_every": 5, "objectives": [{"id": "img", "kind": "image", "asset": asset}]}})
    s.new_history()
    return s


def _image(s):
    return composite_region(s.doc, canvas_region(s.doc.canvas, 60, 40), s.ctx)


def test_losses_are_zero_for_identical_images_and_grow_with_difference(device):
    g = torch.Generator().manual_seed(0)
    a = torch.rand(48, 64, 3, generator=g).to(device)
    noisy = (a + 0.2 * torch.randn(48, 64, 3, generator=g).to(device)).clamp(0, 1)
    for metric in ("mse", "luma", "ssim"):
        assert float(L.image_loss(a, a, metric)) < 1e-6
        assert float(L.image_loss(noisy, a, metric)) > 1e-3
    assert float(L.image_loss(a * 0.5 + 0.2, a, "mse", match_contrast=True)) < 1e-6  # same picture, different contrast
    assert float(L.spectral_loss(a, L.radial_spectrum(a))) < 1e-8
    half = torch.zeros(48, 64, device=device)
    half[:, :32] = 1
    assert float(L.image_loss(noisy, a, "mse", weight=half)) > 0 and float(L.image_loss(torch.where(half[..., None] > 0, a, noisy), a, "mse", weight=half)) < 1e-9


def test_spectrum_slope_of_white_and_brown_noise(device):
    g = torch.Generator().manual_seed(1)
    white = torch.rand(128, 128, 3, generator=g).to(device)
    assert float(L.spectral_loss(white, L.slope_spectrum(0.0, device=device))) < float(L.spectral_loss(white, L.slope_spectrum(2.0, device=device)))


def test_fit_target_cover_contain_and_stretch(device, session):
    asset = session.import_asset(_png(np.full((10, 40, 3), 255, np.uint8)), "wide.png")["id"]
    store = session.ctx.assets
    assert L.fit_target(store, asset, 20, 20, "stretch", device).shape == (20, 20, 4)
    assert float(L.fit_target(store, asset, 20, 20, "cover", device)[..., 3].min()) == 1.0
    contain = L.fit_target(store, asset, 20, 20, "contain", device)[..., 3]
    assert float(contain[0, 10]) == 0.0 and float(contain[10, 10]) == 1.0  # bars above and below


def test_training_changes_the_picture_and_is_one_undo_step(session):
    layer = session.doc.layers[0].id
    before = _image(session)
    key = session.state()["renderKeys"][layer]
    session.train_start(layer)
    first = None
    for _ in range(40):
        session.train_run(0.02)
        first = first or session.trainer.last["total"]
    assert session.trainer.step >= 40 and math.isfinite(session.trainer.last["total"]) and math.isfinite(first)
    assert session.state()["renderKeys"][layer] != key  # previews repaint the layer
    session.train_stop()
    steps = session.trainer.step
    state = session.state()
    assert state["undo"]["undoLabel"] == "Train layer" and state["doc"]["layers"][0]["trained_steps"] == steps and state["project"]["dirty"]
    assert (_image(session) - before).abs().max() > 1e-3
    session.undo()
    assert (_image(session) - before).abs().max() <= 1e-6 and session.doc.layers[0].trained_steps == 0
    session.redo()
    assert session.doc.layers[0].trained_steps == steps


def test_settings_changed_mid_run_apply_on_the_next_slice(session):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.train_run(0.02)
    assert session.trainer.lr == pytest.approx(1e-3)
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 1e-4}})
    session.train_run(0.02)
    assert session.trainer.lr == pytest.approx(1e-4) and session.trainer.status == "running"
    session.apply({"op": "set_train", "id": layer, "props": {"optimizer": "sgd"}})
    session.train_run(0.02)
    assert isinstance(session.trainer._opt, torch.optim.SGD) and session.trainer.status == "running"
    session.train_pause()
    step = session.trainer.step
    assert session.train_run(0.02) is None and session.trainer.step == step
    session.train_resume()
    session.train_run(0.02)
    assert session.trainer.step > step
    session.apply({"op": "reseed", "id": layer, "seed": 5})  # replaces the network: the run ends first
    assert session.trainer.status == "stopped"
    labels = []
    while session.state()["undo"]["canUndo"]:
        labels.append(session.state()["undo"]["undoLabel"])
        session.undo()
    assert labels == ["New seed", "Train layer", "Training settings", "Training settings", "Train layer"]  # in the order they began


def test_a_network_setting_that_keeps_the_weights_does_not_end_the_run(session):
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.train_run(0.02)
    step = session.trainer.step
    session.apply({"op": "set_net", "id": layer, "props": {"z_scale": 2.0, "coord_scale": 3.0}})
    assert session.trainer.status == "running"  # the latent and input scales are read as it goes
    session.train_run(60.0, until_step=step + 2)
    assert session.trainer.step == step + 2 and session.trainer.message is None
    assert session.doc.layers[0].net.z_scale == 2.0
    session.apply({"op": "set_net", "id": layer, "props": {"widths": [8, 8]}})  # a new network: the run ends first
    assert session.trainer.status == "stopped"


def test_training_needs_an_objective_and_stops_itself_on_trouble(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"max_steps": 3}})
    session.train_start(layer)
    for _ in range(10):
        session.train_run(0.05)
    assert session.trainer.status == "stopped" and session.trainer.step == 3 and "limit" in session.trainer.message
    session.apply({"op": "set_train", "id": layer, "props": {"objectives": []}})
    with pytest.raises(CommandError, match="objective"):
        session.train_start(layer)


def test_spectral_and_style_objectives_train(session, monkeypatch):
    layer = session.doc.layers[0].id
    asset = session.doc.layers[0].train.objectives[0].asset
    monkeypatch.setattr(L, "load_vgg", lambda device: L.VGGFeatures().eval().to(device))  # random weights: no download
    objectives = [
        {"id": "sp", "kind": "spectral", "spectrum": "slope", "beta": 2.0},
        {"id": "st", "kind": "style", "asset": asset},
    ]
    session.apply({"op": "set_train", "id": layer, "props": {"objectives": objectives}})
    session.train_start(layer)
    session.train_run(0.3)
    assert session.trainer.status == "running", session.trainer.message
    assert set(session.trainer.last["objectives"]) == {"sp", "st"}


def test_style_and_detail_settings_train(session, monkeypatch):
    layer = session.doc.layers[0].id
    asset = session.doc.layers[0].train.objectives[0].asset
    monkeypatch.setattr(L, "load_vgg", lambda device: L.VGGFeatures().eval().to(device))
    objectives = [
        {"id": "sp", "kind": "spectral", "spectrum": "image", "asset": asset, "band_low": 0.2, "band_high": 0.8, "spectrum_colour": True},
        {"id": "fa", "kind": "spectral", "spectrum": "slope", "beta": 1.5, "spectrum_colour": True},
        {"id": "st", "kind": "style", "asset": asset, "style_scale": 2.0, "style_colour": 0.0},
    ]
    session.apply({"op": "set_train", "id": layer, "props": {"objectives": objectives}})
    session.train_start(layer)
    session.train_run(0.3)
    assert session.trainer.status == "running", session.trainer.message
    assert set(session.trainer.last["objectives"]) == {"sp", "fa", "st"}


def test_training_over_the_socket_reports_progress_and_stays_responsive(session):
    app = create_app(session, None, mads_per_sec=1e15)
    layer = session.doc.layers[0].id
    with TestClient(app, base_url="http://127.0.0.1", headers={"host": "127.0.0.1"}) as client:
        asset = session.doc.layers[0].train.objectives[0].asset
        assert client.get(f"/api/assets/{asset}/thumb").headers["content-type"] == "image/png"
        assert client.get(f"/api/assets/{asset}/info").json() == {"id": asset, "width": 64, "height": 64, "content": [0.0, 0.0, 1.0, 1.0]}
        assert client.get("/api/assets/nope/info").status_code == 404
        with client.websocket_connect("/ws") as ws:

            def until(kind, ok=lambda m: True, limit=400):
                import json

                for _ in range(limit):
                    msg = ws.receive()
                    if msg.get("text"):
                        m = json.loads(msg["text"])
                        if m["type"] == kind and ok(m):
                            return m
                raise AssertionError(f"no {kind}")

            ws.send_json({"type": "train", "action": "start", "layer": layer})
            first = until("train_status", lambda m: m["status"] == "running")
            assert first["reset"]
            later = until("train_status", lambda m: m["step"] >= 10)
            assert later["history"] and later["losses"]["total"] is not None and later["stepsPerSec"] > 0
            assert later["history"][-1][3] == pytest.approx(1e-3)  # each row carries the learning rate, for marking decays
            until("keys")
            sent = time.time()
            ws.send_json({"type": "cmd", "seq": 1, "cmd": {"op": "set_layer", "id": layer, "props": {"opacity": 0.5}}})
            assert until("state", lambda m: m["ack"] == 1)["doc"]["layers"][0]["opacity"] == 0.5
            assert time.time() - sent < 2.0
            ws.send_json({"type": "hello", "seq": 1})  # a reopened window gets the whole history
            again = until("train_status", lambda m: m["reset"])
            assert len(again["history"]) >= 10
            ws.send_json({"type": "train", "action": "pause", "layer": layer})
            paused = until("train_status", lambda m: m["status"] == "paused")
            ws.send_json({"type": "train", "action": "stop", "layer": layer})
            stopped = until("state", lambda m: m["doc"]["layers"][0]["trained_steps"] == paused["step"])
            assert stopped["undo"]["undoLabel"] != "Train layer"  # the opacity edit made during the run sits above it


def _count_input_builds(monkeypatch):
    from cppn_studio.train import trainer as T

    calls = []
    real = T.build_inputs
    monkeypatch.setattr(T, "build_inputs", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_network_inputs_are_built_once_while_nothing_about_them_changes(session, monkeypatch):
    calls = _count_input_builds(monkeypatch)
    layer = session.doc.layers[0].id
    session.train_start(layer)
    for _ in range(4):  # each takes one step at least, however busy the computer
        session.train_run(0.05)
    assert session.trainer.step > 3
    assert len(calls) == 1


def test_network_inputs_are_rebuilt_when_the_layer_moves_or_its_inputs_change(session, monkeypatch):
    calls = _count_input_builds(monkeypatch)
    layer = session.doc.layers[0].id
    session.train_start(layer)
    session.train_run(0.03)
    session.apply({"op": "set_layer", "id": layer, "props": {"transform": {"tx": 0.3}}})
    session.train_run(0.03)
    assert len(calls) == 2
    session.apply({"op": "set_train", "id": layer, "props": {"resolution": 96}})
    session.train_run(0.03)
    assert len(calls) == 3


def test_coordinate_noise_still_builds_inputs_every_step(session, monkeypatch):
    calls = _count_input_builds(monkeypatch)
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"coord_noise": 0.5}})
    session.train_start(layer)
    for _ in range(3):  # each takes one step at least, however busy the computer
        session.train_run(0.05)
    assert len(calls) == session.trainer.step > 1


def test_a_layer_reseeded_while_a_render_was_running_can_still_be_trained(session):
    layer = session.doc.layers[0].id
    with torch.inference_mode():  # the edit was let through in the middle of a render
        session.apply({"op": "reseed", "id": layer, "seed": 999})
    session.apply({"op": "set_train", "id": layer, "props": {"objectives": [{"id": "an", "kind": "anchor"}, {"id": "sp", "kind": "spectral", "source": "original"}]}})
    session.train_start(layer)
    session.train_run(0.3)
    assert session.trainer.status == "running", session.trainer.message


# ---- transparency, single channels, and what an image objective can aim at ----


def _rgba_layer(session):
    """The session's layer with a fourth output: transparency."""
    layer = session.doc.layers[0].id
    session.apply({"op": "set_net", "id": layer, "props": {"output": "rgba"}})
    return layer


def _trained_picture(session, layer_id, objectives, steps=150, **props):
    session.apply({"op": "set_train", "id": layer_id, "props": {"resolution": 64, "lr": 0.01, "objectives": objectives, **props}})
    session.train_reset(layer_id)  # each of these runs starts from nothing
    session.train_start(layer_id)
    session.train_run(60.0, until_step=steps)
    assert session.trainer.status == "running", session.trainer.message
    first, last = session.trainer.history[0][1], session.trainer.history[-1][1]
    session.train_stop()
    layer = next(l for l in session.doc.layers if l.id == layer_id)
    return render_layer(layer, session.doc.canvas, canvas_region(session.doc.canvas, 64, 43), session.ctx), first, last


def _half_see_through():
    """Opaque on the left, fully transparent on the right."""
    arr = np.zeros((32, 48, 4), np.uint8)
    arr[..., :3] = (200, 60, 30)
    arr[:, :24, 3] = 255
    return _png(arr)


def test_a_vignette_is_solid_in_the_middle_and_gone_at_the_corners(device):
    v = L.vignette(64, 40, size=0.9, softness=0.5, device=device)
    assert v.shape == (40, 64, 4) and float(v[..., 3].min()) == 1.0  # the fade is in its brightness
    value = v[..., 0]
    assert float(value[20, 32]) == pytest.approx(1.0) and float(value[0, 0]) == 0.0
    assert float(value[20, 2]) < float(value[20, 12]) <= float(value[20, 30])  # fades toward the edge
    hard = L.vignette(64, 40, size=0.5, softness=0.0, device=device)[..., 0]
    assert set(hard.unique().tolist()) == {0.0, 1.0}
    assert float(L.vignette(64, 40, size=1.5, softness=0.0, device=device)[..., 0].min()) == 1.0  # past the corners: all of it


def test_a_layer_with_transparency_becomes_solid_where_its_target_is_and_stays_free_elsewhere(session):
    """A cropped target says nothing about the canvas around it: not the colour there, and not
    the transparency either, unless the objective is told to clear what the target leaves empty."""
    layer = _rgba_layer(session)
    asset = session.import_asset(_half_see_through(), "half.png")["id"]
    objective = {"id": "img", "kind": "image", "asset": asset, "fit": "stretch"}
    free, first, last = _trained_picture(session, layer, [objective])
    assert float(free[:, :24, 3].mean()) > 0.85   # solid where the target is
    session.undo()  # the same start for the second run
    cleared, _, _ = _trained_picture(session, layer, [{**objective, "outside": "clear"}])
    assert float(cleared[:, :24, 3].mean()) > float(cleared[:, 40:, 3].mean()) + 0.4  # asked to: clear where it is empty
    assert float(free[:, 40:, 3].mean()) > float(cleared[:, 40:, 3].mean()) + 0.3  # by default that side is left alone


def test_the_empty_part_of_a_target_does_not_pull_on_transparency(session):
    layer = _rgba_layer(session)
    asset = session.import_asset(_half_see_through(), "half.png")["id"]
    session.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "sampling": "grid", "objectives": [{"id": "img", "kind": "image", "asset": asset, "fit": "stretch", "channels": "a"}]}})
    session.train_start(layer)
    session.train_run(0.05, until_step=1)  # sets the run up
    trainer = session.trainer
    out = torch.rand(43, 64, 4, device=session.device, requires_grad=True)
    trainer._loss(session.doc.layers[0].train.objectives[0], out, None, None).backward()
    assert float(out.grad[:, 40:, 3].abs().max()) == 0.0 and float(out.grad[:, :24, 3].abs().max()) > 0.0
    session.train_stop()


def test_transparency_alone_can_be_trained_toward_a_vignette(session):
    layer = _rgba_layer(session)
    objectives = [{"id": "fade", "kind": "image", "source": "vignette", "channels": "a", "size": 0.8, "softness": 0.6}]
    picture, first, last = _trained_picture(session, layer, objectives)
    alpha = picture[..., 3]
    assert float(alpha[16:27, 24:40].mean()) > float(alpha[:5, :8].mean()) + 0.4  # solid centre, clear corner


def test_a_vignette_trains_brightness_on_a_layer_without_transparency(session):
    layer = session.doc.layers[0].id  # three outputs: no transparency
    objectives = [{"id": "v", "kind": "image", "source": "vignette", "channels": "rgb", "size": 0.8, "softness": 0.6}]
    picture, first, last = _trained_picture(session, layer, objectives)
    light = picture[..., :3].mean(-1)
    assert float(light[16:27, 24:40].mean()) > float(light[:5, :8].mean()) + 0.4  # light centre, dark corner


def test_a_vignette_can_be_on_one_colour(session):
    layer = session.doc.layers[0].id
    objectives = [{"id": "v", "kind": "image", "source": "vignette", "channels": "r", "size": 0.8, "softness": 0.6}]
    picture, first, last = _trained_picture(session, layer, objectives)
    red = picture[..., 0]
    assert float(red[16:27, 24:40].mean()) > float(red[:5, :8].mean()) + 0.3  # red follows the vignette


def test_one_channel_can_be_trained_toward_another_layer(session):
    layer = session.doc.layers[0].id
    other = session.apply({"op": "add_cppn", "seed": 21, "preset": "tiny"})
    session.apply({"op": "set_layer", "id": other, "props": {"visible": False}})  # it need not be showing
    want = render_layer(session.doc.layers[1], session.doc.canvas, canvas_region(session.doc.canvas, 64, 43), session.ctx)
    before = render_layer(session.doc.layers[0], session.doc.canvas, canvas_region(session.doc.canvas, 64, 43), session.ctx)
    picture, first, last = _trained_picture(session, layer, [{"id": "red", "kind": "image", "source": "layer", "layer": other, "channels": "r"}], steps=200)
    gap = lambda img, c: float(((img[..., c] - want[..., c]) ** 2).mean())  # noqa: E731
    assert gap(picture, 0) != gap(before, 0)  # red moved: the other layer's red reached the loss


def test_an_objective_that_cannot_run_says_why(session):
    layer = session.doc.layers[0].id  # three outputs: no transparency
    for objective, words in [
        ({"id": "a", "kind": "image", "source": "vignette", "channels": "a"}, "RGBA"),
        ({"id": "b", "kind": "image", "source": "layer", "layer": "gone"}, "no longer"),
        ({"id": "c", "kind": "image", "source": "layer", "layer": layer}, "itself"),
    ]:
        session.apply({"op": "set_train", "id": layer, "props": {"objectives": [objective]}})
        session.train_start(layer)
        session.train_run(0.2)
        assert session.trainer.status == "stopped" and words in session.trainer.message, session.trainer.message
        session.train_stop()
    with pytest.raises(CommandError, match="channels"):
        session.apply({"op": "set_train", "id": layer, "props": {"objectives": [{"id": "d", "kind": "image", "source": "vignette", "channels": "rx"}]}})
    with pytest.raises(CommandError, match="outside"):
        session.apply({"op": "set_train", "id": layer, "props": {"objectives": [{"id": "f", "kind": "image", "source": "layers", "outside": "black"}]}})
    with pytest.raises(CommandError, match="vignette"):
        session.apply({"op": "set_train", "id": layer, "props": {"objectives": [{"id": "e", "kind": "image", "source": "vignette", "size": 0}]}})


# ---- a layer's training state: the optimiser, the step count and the loss history ----


def _picture(session, layer_id):
    layer = next(l for l in session.doc.layers if l.id == layer_id)
    return render_layer(layer, session.doc.canvas, canvas_region(session.doc.canvas, 64, 43), session.ctx)[..., :3].clone()


def _steps(session, n):
    start = session.trainer.step
    while session.trainer.status == "running" and session.trainer.step < start + n:
        session.train_run(5.0, until_step=start + n)
    assert session.trainer.step == start + n, session.trainer.message


def _run_in(session, layer_id, n=300):
    """A run long enough for the learning rate to have come down a long way."""
    session.apply({"op": "set_train", "id": layer_id, "props": {"lr": 0.01, "lr_decay": 0.5, "decay_every": 50}})
    session.train_start(layer_id)
    _steps(session, n)


def test_starting_again_carries_on_where_the_last_run_stopped(session):
    layer = session.doc.layers[0].id
    _run_in(session, layer)
    before = _picture(session, layer)
    _steps(session, 20)
    settled = float((_picture(session, layer) - before).abs().mean())  # how much 20 steps move a settled picture
    lr, rows = session.trainer.lr, len(session.trainer.history)
    session.train_stop()

    before = _picture(session, layer)
    session.train_start(layer)
    assert session.trainer.step == 320 and len(session.trainer.history) == rows  # the count and the chart go on
    _steps(session, 20)
    assert session.trainer.lr == pytest.approx(lr) and session.trainer.lr < 0.001  # not back at 0.01
    assert float((_picture(session, layer) - before).abs().mean()) < 3 * settled  # and the picture is not shaken up
    assert session.trainer.history[-1][0] == 340
    session.train_stop()
    assert session.state()["trainStates"] == {layer: 340}


def test_starting_fresh_is_something_you_ask_for(session):
    layer = session.doc.layers[0].id
    _run_in(session, layer, 120)
    picture = _picture(session, layer)
    session.train_reset(layer)
    assert session.trainer is None and session.state()["trainStates"] == {}
    assert torch.equal(_picture(session, layer), picture)  # only the training state goes, not the picture
    session.train_start(layer)
    _steps(session, 1)
    assert session.trainer.step == 1 and session.trainer.lr == pytest.approx(0.01) and len(session.trainer.history) == 1
    session.train_stop()


def test_a_layer_trained_before_its_state_was_kept_resumes_its_schedule(session, tmp_path):
    """Projects from earlier versions know how long a layer was trained, and nothing else."""
    layer = session.doc.layers[0].id
    _run_in(session, layer, 120)
    session.train_stop()
    session.ctx.nets.drop_training(layer)  # as such a project opens: steps counted, no state
    assert session.doc.layers[0].trained_steps == 120
    session.train_start(layer)
    _steps(session, 1)
    assert session.trainer.step == 121 and session.trainer.lr == pytest.approx(0.01 * 0.5**2)  # not back at the top
    session.train_stop()
    session.train_reset(layer)  # and asking for a fresh start still gives one, also after saving and reopening
    session.save(tmp_path / "fresh.cppn")
    session.open(tmp_path / "fresh.cppn")
    session.train_start(layer)
    _steps(session, 1)
    assert session.trainer.step == 1 and session.trainer.lr == pytest.approx(0.01)
    session.train_stop()


def test_a_step_limit_counts_the_steps_of_this_run(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"max_steps": 5}})
    for expected in (5, 10):
        session.train_start(layer)
        session.train_run(5.0)
        assert session.trainer.status == "stopped" and session.trainer.step == expected


def test_copies_of_a_layer_carry_on_its_training(session):
    layer = session.doc.layers[0].id
    _run_in(session, layer, 120)
    session.train_stop()
    dup = session.apply({"op": "duplicate_layer", "id": layer})
    session.copy_layers([layer])
    session.apply({"op": "reseed", "id": layer, "seed": 5})  # the source starts again: its own state goes
    pasted = session.apply({"op": "paste_layers"})
    assert session.state()["trainStates"] == {dup: 120, pasted: 120}
    for copy_id in (dup, pasted):
        session.train_start(copy_id)
        _steps(session, 1)
        assert session.trainer.step == 121 and session.trainer.lr < 0.01 and len(session.trainer.history) > 100
        session.train_stop()
    session.train_start(layer)
    _steps(session, 1)
    assert session.trainer.step == 1 and session.trainer.lr == pytest.approx(0.01)
    session.train_stop()


def test_undo_and_redo_take_the_training_state_with_the_weights(session):
    layer = session.doc.layers[0].id
    _run_in(session, layer, 60)
    session.train_stop()
    session.train_start(layer)
    _steps(session, 30)
    session.train_stop()
    session.undo()  # the second run
    assert session.state()["trainStates"] == {layer: 60}
    session.redo()
    assert session.state()["trainStates"] == {layer: 90}
    session.apply({"op": "reseed", "id": layer, "seed": 5})
    assert session.state()["trainStates"] == {}
    session.undo()  # the old network is back, and so is where it left off
    assert session.state()["trainStates"] == {layer: 90}
    session.train_start(layer)
    _steps(session, 1)
    assert session.trainer.step == 91
    session.train_stop()


def test_an_undone_run_is_no_longer_reported_as_the_last_run(session):
    """The Train tab shows the last run's steps and chart while its trainer stands: once undo or
    redo puts back another training state, that run is not where the layer is any more."""
    layer = session.doc.layers[0].id
    _run_in(session, layer, 20)
    session.train_stop()
    assert session.trainer is not None  # the stopped run still answers for its chart
    session.undo()
    assert session.trainer is None and session.train_history(layer)["step"] == 0
    session.redo()
    assert session.trainer is None and session.train_history(layer)["step"] == 20


def test_a_saved_project_keeps_the_training_state_and_the_chart(session, tmp_path):
    layer = session.doc.layers[0].id
    _run_in(session, layer, 120)
    session.train_stop()
    history = session.train_history(layer)
    assert history["step"] == 120 and len(history["history"]) == 120
    session.save(tmp_path / "trained.cppn")
    session.new(300, 200, 72)
    session.open(tmp_path / "trained.cppn")
    assert session.state()["trainStates"] == {layer: 120}
    assert session.train_history(layer) == history
    before = _picture(session, layer)
    session.train_start(layer)
    _steps(session, 10)
    assert session.trainer.step == 130 and session.trainer.lr < 0.01
    assert float((_picture(session, layer) - before).abs().mean()) < 0.02  # ten steps at the old pace, not a fresh start
    session.train_stop()


# ---- transparency that fades out around the target's outline ----


def _square(device):
    """A 21 x 21 opaque square in the middle of an 81 x 101 picture: rows 30..50, columns 40..60."""
    alpha = torch.zeros(81, 101, device=device)
    alpha[30:51, 40:61] = 1.0
    return alpha


def test_a_feathered_outline_is_solid_on_the_target_and_fades_with_distance(device):
    alpha = _square(device)
    fade = L.feathered_alpha(alpha, feather=10 / 81, edge=0.0)  # widths are fractions of the picture's height
    assert fade.shape == alpha.shape
    assert float(fade[alpha > 0].min()) == pytest.approx(1.0)  # the target itself stays solid
    assert float(fade[40, 61]) > 0.95 and 0.4 < float(fade[40, 65]) < 0.6 and float(fade[40, 72]) == 0.0  # 0.5, 4.5 and 11.5 px out
    assert float(fade[40, 62]) > float(fade[40, 64]) > float(fade[40, 68])
    # distance is measured as the crow flies: 3 across and 4 down from a corner is as far as 5 straight out
    assert float(fade[54, 63]) == pytest.approx(float(fade[40, 65]), abs=0.02)


def test_the_edge_of_the_fade_can_be_shifted_out_or_in(device):
    alpha = _square(device)
    out = L.feathered_alpha(alpha, feather=10 / 81, edge=6 / 81)
    assert float(out[40, 65]) == pytest.approx(1.0) and 0.0 < float(out[40, 70]) < 1.0  # still solid 4.5 px out
    inward = L.feathered_alpha(alpha, feather=10 / 81, edge=-6 / 81)
    assert float(inward[40, 59]) < 1.0 and float(inward[40, 50]) == pytest.approx(1.0)  # the fade begins inside the target
    hard = L.feathered_alpha(alpha, feather=0.0, edge=3 / 81)
    assert set(hard.unique().tolist()) == {0.0, 1.0} and float(hard[40, 63]) == 1.0 and float(hard[40, 64]) == 0.0


def test_fading_out_around_the_target_is_trained_everywhere(session):
    layer = _rgba_layer(session)
    asset = session.import_asset(_half_see_through(), "half.png")["id"]
    objective = {"id": "img", "kind": "image", "asset": asset, "fit": "stretch", "channels": "a", "outside": "fade", "feather": 0.3, "edge": 0.05}
    session.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "objectives": [objective]}})
    session.train_start(layer)
    session.train_run(0.05, until_step=1)
    out = torch.rand(43, 64, 4, device=session.device, requires_grad=True)
    session.trainer._loss(session.doc.layers[0].train.objectives[0], out, None, None).backward()
    assert float(out.grad[:, 60:, 3].abs().max()) > 0.0  # far from the target counts too: it is asked to be clear
    session.train_stop()
    for bad in ({"outside": "fade", "feather": -0.1}, {"outside": "fade", "edge": 3}, {"outside": "blur"}):
        with pytest.raises(CommandError):
            session.apply({"op": "set_train", "id": layer, "props": {"objectives": [{**objective, **bad}]}})


def test_a_network_reading_another_layer_through_an_image_input_trains(session):
    layer = session.doc.layers[0].id
    paint = session.apply({"op": "add_pixels"})
    session.apply({"op": "fill", "id": paint, "on": "layer", "colour": "#ff8000"})
    session.apply({"op": "set_net", "id": layer, "props": {"image_inputs": [{"asset": "", "layer": paint, "channels": "rgba"}]}})
    session.train_start(layer)
    for _ in range(10):
        session.train_run(0.02)
    assert session.trainer.step >= 10 and session.trainer.last["total"] == session.trainer.last["total"]  # finite
    session.train_stop()


# ---- absolute and multi-scale errors, averaged weights (EMA) ----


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
def test_bad_errors_and_scales_are_refused(session, bad):
    layer = session.doc.layers[0]
    o = dict(vars(layer.train.objectives[0]), **bad)
    with pytest.raises(CommandError):
        session.apply({"op": "set_train", "id": layer.id, "props": {"objectives": [o]}})


def _weights(session):
    net = session.ctx.nets.get(session.doc.layers[0])
    return torch.cat([p.detach().flatten().clone() for p in net.parameters()])


def _train(session, steps, **props):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.02, **props}})
    session.train_start(layer)
    while session.trainer.step < steps:
        session.train_run(0.05, until_step=steps)
    session.train_stop()
    return _weights(session)


def test_smoothing_keeps_the_average_of_the_weights_not_the_last(session):
    start = _weights(session)
    raw = _train(session, 20)
    session.undo()
    assert torch.allclose(_weights(session), start)
    smooth = _train(session, 20, ema=0.9)
    # the average lags behind: it has moved from the start, less far than the raw weights did
    assert 0 < (smooth - start).norm() < (raw - start).norm()


def test_smoothed_previews_show_the_average_while_training(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_train", "id": layer, "props": {"lr": 0.02, "ema": 0.9}})
    start = _weights(session)
    session.train_start(layer)
    while session.trainer.step < 5:  # slices end on time as well as on a step: go on until there
        session.train_run(0.05, until_step=5)
    trainer = session.trainer
    shown = _weights(session)  # between slices the network holds what previews draw: the average
    average = torch.cat([a.flatten() for a in trainer._average])
    raw = torch.cat([r.flatten() for r in trainer._raw])
    assert torch.allclose(shown, average) and not torch.allclose(shown, start)
    assert not torch.allclose(shown, raw)  # the raw weights are kept aside, not lost
    session.train_run(30, until_step=6)  # the next slice takes up the raw weights and steps on
    assert trainer.step == 6
    session.train_stop()


def test_undo_during_a_run_takes_back_a_stroke_made_in_it_before_the_run(session):
    """A run sits in the history where it began: Ctrl+Z during it undoes the stroke made while it
    ran (the step the undo button names), then the run."""
    layer = session.doc.layers[0]
    seeded = {k: v.clone() for k, v in session.ctx.nets.get(layer).state_dict().items()}
    unmasked = session.doc.layers[0].mask
    session.train_start(layer.id)
    session.train_run(0.02)
    session.apply({"op": "paint", "id": layer.id, "on": "mask", "points": [[-0.6, 0.1], [0.4, 0.3]], "size": 0.5, "erase": True})
    masked = session.doc.layers[0].mask
    assert masked != unmasked
    session.train_run(0.02)
    assert session.state()["undo"]["undoLabel"] == "Paint mask"
    session.undo()
    steps = session.doc.layers[0].trained_steps
    assert (session.trainer is None or session.trainer.status == "stopped") and steps > 0
    assert session.doc.layers[0].mask == unmasked  # the stroke is gone, the run's steps kept
    assert session.state()["undo"]["undoLabel"] == "Train layer"
    session.undo()
    assert session.doc.layers[0].trained_steps == 0
    net = session.ctx.nets.get(session.doc.layers[0]).state_dict()
    assert all(torch.allclose(net[k].cpu(), seeded[k].cpu()) for k in seeded)
    session.redo()
    assert session.doc.layers[0].trained_steps == steps and session.doc.layers[0].mask == unmasked
    session.redo()
    assert session.doc.layers[0].trained_steps == steps and session.doc.layers[0].mask == masked
