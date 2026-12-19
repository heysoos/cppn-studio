"""Training sees a layer as the canvas shows it: through its colour settings and effects."""

import random
import types

import pytest
import torch

from cppn_studio.app.session import Session
from cppn_studio.effects import registry
from cppn_studio.effects.base import EffectSpec
from cppn_studio.train import trainer as T


def _session(tmp_path, effects=(), **props):
    s = Session(torch.device("cpu"), tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 64, "height_px": 64}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [16, 16], "z_dim": 2}})
    for kind, params in effects:
        s.apply({"op": "add_effect", "id": layer, "kind": kind, "params": params})
    objectives = [{"id": "vig", "kind": "image", "source": "vignette", "metric": "mse"}]
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "warmup": 0, "objectives": objectives, **props}})
    return s, layer


def _spy(monkeypatch):
    """Record the picture each _loss call is given."""
    seen = []
    real = T.Trainer._loss

    def loss(self, o, rgba, *a, **k):
        seen.append(rgba.detach().clone())
        return real(self, o, rgba, *a, **k)

    monkeypatch.setattr(T.Trainer, "_loss", loss)
    return seen


def _run(s, layer, steps=1):
    torch.manual_seed(0)
    random.seed(0)
    s.train_start(layer)
    s.train_run(60.0, until_step=steps)


def test_through_threshold_changes_loss_input(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    s, layer = _session(tmp_path, [("threshold", {"level": 0.5, "softness": 0.0})])
    _run(s, layer)
    rgb = seen[0][..., :3]
    luma = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    assert ((luma < 0.1) | (luma > 0.9)).float().mean() > 0.95  # soft stand-in is 0.05 wide: near-binary
    plain, _ = _session(tmp_path / "plain")
    seen.clear()
    _run(plain, plain.doc.layers[0].id)
    p = seen[0][..., :3]
    pl = p[..., 0] * 0.299 + p[..., 1] * 0.587 + p[..., 2] * 0.114
    assert ((pl < 0.1) | (pl > 0.9)).float().mean() < 0.95


def test_through_off_unchanged(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    s, layer = _session(tmp_path / "a", [("threshold", {})], through_effects=False)
    _run(s, layer)
    plain, pl = _session(tmp_path / "b")
    off = seen[0]
    seen.clear()
    _run(plain, pl)
    assert torch.allclose(off, seen[0])


def test_gradients_reach_net(tmp_path):
    s, layer = _session(tmp_path, [("blur", {})])
    net = s.ctx.nets.get(s.doc.layers[0])
    before = torch.cat([p.detach().flatten().clone() for p in net.parameters()])
    _run(s, layer)
    after = torch.cat([p.detach().flatten() for p in s.ctx.nets.get(s.doc.layers[0]).parameters()])
    assert not torch.equal(before, after)


def test_scatter_falls_back(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    s, layer = _session(tmp_path / "a", [("blur", {})], sampling="scatter", points=500)
    _run(s, layer, 2)
    assert [e["text"] for e in s.train_events_of(layer)] == ["Effects that read neighbours train on the full grid."]
    assert seen[0].shape[:2] == (64, 64)  # the grid, not points
    assert T.needs_grid(s.doc.layers[0])

    seen.clear()
    t, tl = _session(tmp_path / "b", [("threshold", {})], sampling="scatter", points=500)
    _run(t, tl)
    assert t.train_events_of(tl) == []
    assert seen[0].shape == (500, 1, 4)  # scatter kept
    assert not T.needs_grid(t.doc.layers[0])


def test_skip_left_out(tmp_path, monkeypatch):
    mod = types.SimpleNamespace(
        SPEC=EffectSpec(kind="stub_skip", label="Stub", group="Tone", help="", params=(), training="skip", local=False, picture="curve", training_note="left out"),
        REACH=0,
        apply=lambda rgba, p, soft=False: torch.zeros_like(rgba),
    )
    monkeypatch.setitem(registry.effects(), "stub_skip", mod)  # removed again when the test ends
    seen = _spy(monkeypatch)
    s, layer = _session(tmp_path, [], sampling="scatter", points=500)
    from cppn_studio.document.model import Effect

    s.doc.layers[0].effects.append(Effect(id="fx-stub", kind="stub_skip", params={}))
    assert not T.through(s.doc.layers[0])
    assert not T.needs_grid(s.doc.layers[0])
    _run(s, layer)
    assert float(seen[0].abs().sum()) > 0  # the stub would have zeroed it


def test_goal_chart_shows_the_layer_with_its_effects(tmp_path):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (128, 128, 128)).save(buf, format="PNG")
    s, layer = _session(tmp_path, [("threshold", {"level": 0.5, "softness": 0.0})])
    asset = s.import_asset(buf.getvalue(), "grey.png")["id"]
    s.apply({"op": "set_train", "id": layer, "props": {"objectives": [{"id": "g", "kind": "image", "asset": asset, "metric": "mse"}]}})
    bars = s.objective_chart(layer, "g")["layer"]
    assert sum(bars[1:-1]) < 0.05  # near all or nothing (training's stand-in for the step is a little soft)
    s.apply({"op": "set_train", "id": layer, "props": {"through_effects": False}})
    assert sum(s.objective_chart(layer, "g")["layer"][1:-1]) > 0.2


NOTICE = "Effects that read neighbours train on the full grid."


def test_the_grid_notice_is_an_event_and_the_run_is_not_stopped(tmp_path):
    s, layer = _session(tmp_path, [("blur", {})], sampling="scatter", points=500)
    s.train_start(layer)
    s.train_run(60.0, until_step=2)
    assert s.trainer.message is None  # what the MCP train tool reads as "stopped"
    s.train_pause()
    s.train_resume()
    s.train_run(60.0, until_step=4)
    assert s.trainer.message is None
    assert [e["text"] for e in s.train_events_of(layer)].count(NOTICE) == 1


def test_mcp_train_with_blur_on_scatter_reports_no_stop(device, tmp_path):
    import json

    from cppn_studio.mcp.studio import Studio

    st = Studio(device, tmp_path / "work", presets_home=tmp_path / "home", seed=4)
    st.call("new_project", {"width": 64, "height": 64})
    lid = st.session.doc.layers[0].id
    st.call("apply", {"commands": [
        {"op": "set_net", "id": lid, "props": {"widths": [16], "z_dim": 2}},
        {"op": "add_effect", "id": lid, "kind": "blur"},
        {"op": "set_train", "id": lid, "props": {"resolution": 64, "sampling": "scatter", "objectives": [{"id": "v", "kind": "image", "source": "vignette"}]}},
    ]})  # fmt: skip
    content = st.call("train", {"layer": lid, "steps": 3})
    report = json.loads("\n".join(c["text"] for c in content if c["type"] == "text"))
    assert "stopped" not in report
    assert NOTICE in [e["text"] for e in st.session.train_events_of(lid)]


def test_original_picture_shows_effects(tmp_path):
    s, layer = _session(tmp_path, [("threshold", {"level": 0.5, "softness": 0.0})])
    s.train_anchor(layer)
    shown = s.original_image(layer, 64)
    assert set(shown.flatten().tolist()) <= {0, 255}  # a hard threshold: black and white only
    s.apply({"op": "set_train", "id": layer, "props": {"through_effects": False}})
    assert len(set(s.original_image(layer, 64).flatten().tolist())) > 2


def test_original_picture_key_changes_with_effects():
    from pathlib import Path

    src = (Path(__file__).parent.parent / "frontend/src/components/TrainTab.tsx").read_text(encoding="utf-8")
    body = src[src.index("function useOriginalVersion") :][:700]
    assert "effects" in body and "through_effects" in body


def test_area_sampling_with_mirror_matches_the_canvas(tmp_path, monkeypatch):
    import io

    import numpy as np
    from PIL import Image

    from cppn_studio.composite.compositor import layer_rgba

    s, layer = _session(tmp_path, [("mirror", {})])
    a = np.zeros((64, 64, 4), np.uint8)
    a[8:28, 36:60] = 255  # the goal covers a corner: the area is fitted to it
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    asset = s.import_asset(buf.getvalue(), "corner.png")["id"]
    s.apply({"op": "set_train", "id": layer, "props": {"sampling": "area", "objectives": [{"id": "o", "kind": "image", "asset": asset, "metric": "mse"}]}})
    pairs = []
    real = T.Trainer._loss

    def loss(self, o, rgba, *args, **kw):
        L = self._slice["layer"]
        canvas = layer_rgba(L, self._slice["doc"].canvas, self._slice["region"], self.ctx)
        pairs.append((rgba.detach().clone(), canvas, self._slice["region"]))
        return real(self, o, rgba, *args, **kw)

    monkeypatch.setattr(T.Trainer, "_loss", loss)
    _run(s, layer)
    got, want, region = pairs[0]
    assert region.width < 64 or region.height < 64  # it really is a part of the canvas
    assert torch.allclose(got[..., :3], want[..., :3], atol=1e-3)


def test_training_on_a_portrait_canvas_measures_sizes_against_its_short_side(tmp_path, monkeypatch):
    s, layer = _session(tmp_path, [("blur", {"radius": 0.05})])
    s.apply({"op": "set_canvas", "props": {"width_px": 32, "height_px": 64}})
    spaces = []
    real = T.effected
    monkeypatch.setattr(T, "effected", lambda rgba, l, fx, space, **k: spaces.append(space) or real(rgba, l, fx, space, **k))
    _run(s, layer)
    assert spaces and all(sp.short == pytest.approx(1.0) for sp in spaces)


def test_new_run_from_step_zero_clears_old_marks(tmp_path):
    s, layer = _session(tmp_path)
    _run(s, layer, 2)
    s.apply({"op": "set_train", "id": layer, "props": {"lr": 0.002}})
    assert s.train_events_of(layer)  # an edit during the run is a mark under the loss chart
    version = s.events_version
    s.train_stop()
    s.apply({"op": "reseed", "id": layer, "seed": 123})  # starts the weights again: drops the training state
    s.train_start(layer)
    assert s.trainer.step == 0
    assert s.train_events_of(layer) == []
    assert s.events_version > version  # so the UI refreshes


def test_reshaping_a_trained_network_carries_its_count_on(tmp_path):
    s, layer = _session(tmp_path)
    _run(s, layer, 2)
    s.train_stop()
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [8, 8]}})  # keeps the weights that fit
    s.train_start(layer)
    assert s.trainer.step == 2
    s.train_stop()


def test_rerolling_the_network_mid_run_starts_the_next_run_afresh(tmp_path):
    s, layer = _session(tmp_path)
    _run(s, layer, 2)
    s.apply({"op": "set_train", "id": layer, "props": {"lr": 0.002}})
    assert s.trainer.status == "running"
    s.apply({"op": "reseed", "id": layer, "seed": 123})  # while it still runs
    s.train_start(layer)
    assert s.trainer.step == 0
    assert s.train_events_of(layer) == []
