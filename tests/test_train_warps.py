"""Training through a warp (Mirror, Twirl) asks the network at the moved places instead of
moving its pixels: nothing drawn is thrown away, and scatter and patches keep working."""

import random

import pytest
import torch

from cppn_studio.app.session import Session
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space
from cppn_studio.net.coords import canvas_region, region_grid, to_layer_space
from cppn_studio.train import trainer as T


def _session(tmp_path, effects=(), **props):
    s = Session(torch.device("cpu"), tmp_path / "work", tmp_path / "home", seed=4)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_canvas", "props": {"width_px": 96, "height_px": 96}})
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [16, 16], "z_dim": 2}})
    for kind, params in effects:
        s.apply({"op": "add_effect", "id": layer, "kind": kind, "params": params})
    objectives = [{"id": "vig", "kind": "image", "source": "vignette", "metric": "mse"}]
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 96, "warmup": 0, "ema": 0, "objectives": objectives, **props}})
    return s, layer


def _step(s, layer, monkeypatch, pixel_path: bool):
    """One step: the picture the loss saw, the loss, and the network's gradient."""
    seen = []
    real = T.Trainer._loss

    def loss(self, o, rgba, *a, **k):
        value = real(self, o, rgba, *a, **k)
        seen.append((rgba.detach().clone(), float(value.detach())))
        return value

    with monkeypatch.context() as m:
        m.setattr(T.Trainer, "_loss", loss)
        if pixel_path:  # the old way: every effect moves pixels, on the whole padded grid
            m.setattr(T, "split_effects", lambda l: ([], T.trained_effects(l) if T.through(l) else []))
        torch.manual_seed(0)
        random.seed(0)
        s.train_start(layer)
        s.train_run(60.0, until_step=1)
    net = s.ctx.nets.get(s.doc.layers[0])
    grad = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
    return seen[0][0], seen[0][1], grad


CASES = {
    "mirror line": ("mirror", {"centre": [0.13, -0.07], "angle": 0.4}),
    "mirror 6": ("mirror", {"centre": [0.05, 0.02], "angle": 0.2, "segments": 6}),
    "mirror 4": ("mirror", {"centre": [0.11, 0.05], "angle": 0.3, "segments": 4}),
    "twirl": ("twirl", {"centre": [0.1, -0.05], "angle": 2.0, "radius": 0.6}),
    "ripple waves": ("ripple", {"centre": [0.1, -0.05], "amount": 0.03, "wavelength": 0.3, "angle": 0.5}),
    "ripple rings": ("ripple", {"centre": [0.1, -0.05], "amount": 0.03, "wavelength": 0.3, "shape": "Rings"}),
    "polar": ("polar", {"centre": [0.07, -0.03], "radius": 0.8, "angle": 0.3}),
    "repeat": ("repeat", {"centre": [0.06, 0.03], "size": 0.5, "angle": 0.2}),
    "repeat mirrored": ("repeat", {"centre": [0.06, 0.03], "size": 0.4, "mirror": True}),
    "repeat vertical": ("repeat", {"centre": [0.06, 0.03], "height": 0.2, "direction": "Vertical"}),
}


@pytest.mark.parametrize("name", list(CASES))
def test_coordinate_path_matches_the_pixel_path(tmp_path, monkeypatch, name):
    kind, params = CASES[name]
    a, la = _session(tmp_path / "a", [(kind, params)])
    b, lb = _session(tmp_path / "b", [(kind, params)])
    got, loss, grad = _step(a, la, monkeypatch, pixel_path=False)
    want, want_loss, want_grad = _step(b, lb, monkeypatch, pixel_path=True)
    assert got.shape == want.shape
    diff = (got - want).abs()
    assert float(diff.mean()) < 5e-3 and float(diff.max()) < 0.1, (name, float(diff.mean()), float(diff.max()))
    assert loss == pytest.approx(want_loss, rel=0.02)
    cos = float(torch.nn.functional.cosine_similarity(grad, want_grad, dim=0))
    assert cos > 0.99, (name, cos)


def test_warp_points_match_apply_on_a_grid():
    """warp() at the pixel centres reads exactly where apply() reads."""
    region = canvas_region(type("C", (), {"width_px": 40, "height_px": 30})(), 40, 30)
    from cppn_studio.document.model import Effect, Transform

    space = Space(region, Transform(tx=0.1, ty=-0.2, rotation=0.3, scale=1.2), short=2.0)
    torch.manual_seed(1)
    img = torch.rand(30, 40, 4)
    for kind, params in CASES.values():
        e = Effect(id="e", kind=kind, params=params)
        mod = registry.effects()[kind]
        from cppn_studio.effects.base import resolve

        px = mod.apply(img, resolve(mod.SPEC, params, space))
        xy = region_grid(region, "cpu")
        moved = registry.warp_points(xy, [e], space, region)
        # read the image at the moved document points, as apply would
        from cppn_studio.effects.base import sample_at

        cols = (moved[..., 0] - region.x0) / ((region.x1 - region.x0) / region.width)
        rows = (moved[..., 1] - region.y0) / ((region.y1 - region.y0) / region.height)
        assert torch.allclose(sample_at(img, cols, rows), px, atol=1e-4), kind


def test_only_warps_keep_scatter(tmp_path):
    s, layer = _session(tmp_path / "a", [("mirror", {"segments": 6})], sampling="scatter", points=500)
    assert not T.needs_grid(s.doc.layers[0])
    assert T.sampling_of(s.doc.layers[0]) == "scatter"
    t, tl = _session(tmp_path / "b", [("mirror", {}), ("blur", {})], sampling="scatter", points=500)
    assert T.needs_grid(t.doc.layers[0])
    u, ul = _session(tmp_path / "c", [("twirl", {}), ("mirror", {})], sampling="patches")
    assert not T.needs_grid(u.doc.layers[0])
    v, vl = _session(tmp_path / "d", [("blur", {}), ("mirror", {})], sampling="scatter", points=500)
    assert T.needs_grid(v.doc.layers[0])  # a warp after a blur moves blurred pixels: the grid stays
    w, wl = _session(tmp_path / "e", [("threshold", {}), ("mirror", {})], sampling="scatter", points=500)
    warps, rest = T.split_effects(w.doc.layers[0])  # a pixel-by-pixel effect before a warp does not stop it
    assert [e.kind for e in warps] == ["mirror"] and [e.kind for e in rest] == ["threshold"]
    assert not T.needs_grid(w.doc.layers[0])


def test_scatter_through_mirror_trains_on_points_without_the_notice(tmp_path, monkeypatch):
    seen = []
    real = T.Trainer._loss
    monkeypatch.setattr(T.Trainer, "_loss", lambda self, o, rgba, *a, **k: seen.append(rgba.shape) or real(self, o, rgba, *a, **k))
    s, layer = _session(tmp_path, [("mirror", {"segments": 6})], sampling="scatter", points=500)
    torch.manual_seed(0)
    s.train_start(layer)
    s.train_run(60.0, until_step=2)
    assert seen[0] == (500, 1, 4)
    assert s.train_events_of(layer) == []
    assert s.trainer.message is None


def test_scattered_points_read_the_network_at_the_mirrored_place(tmp_path, monkeypatch):
    """A point on the mirrored side gets the network's value at its reflection."""
    s, layer = _session(tmp_path, [("mirror", {})], sampling="scatter", points=200)
    L = s.doc.layers[0]
    xy = torch.tensor([[0.5, 0.2], [-0.5, 0.2], [0.3, -0.7]])
    pts = T.layer_points(L, s.doc.canvas, xy, canvas_region(s.doc.canvas, 96, 96))
    assert torch.allclose(pts[0], pts[1], atol=1e-5)  # the right side reads the left
    want = to_layer_space(torch.tensor([[-0.5, 0.2], [-0.3, -0.7]]), L.transform)
    assert torch.allclose(pts[1], want[0], atol=1e-5)  # the left side is kept
    assert torch.allclose(pts[2], want[1], atol=1e-5)


def test_warped_points_clamp_to_the_canvas_as_the_picture_does(tmp_path):
    # a mirror line near the left edge reflects the right side off the canvas: clamped to its edge pixels
    s, layer = _session(tmp_path, [("mirror", {"centre": [-0.8, 0.0]})])
    L = s.doc.layers[0]
    region = canvas_region(s.doc.canvas, 96, 96)
    pts = T.layer_points(L, s.doc.canvas, torch.tensor([[0.9, 0.0]]), region)
    edge = to_layer_space(torch.tensor([[-1.0 + 1.0 / 96, 0.0]]), L.transform)  # the first pixel centre
    assert torch.allclose(pts, edge, atol=1e-5)


def _evaluations(s, layer, monkeypatch):
    """How many points the network is asked at in one step."""
    asked = []
    real = T.Trainer._made

    def made(self, net, z, l, block, part=None, watch=None):
        out = real(self, net, z, l, block, part, watch)
        asked.append(out.shape[0])
        return out

    monkeypatch.setattr(T.Trainer, "_made", made)
    torch.manual_seed(0)
    s.train_start(layer)
    s.train_run(60.0, until_step=1)
    return sum(asked)


def test_a_kaleidoscope_asks_the_network_once_per_spot_it_reads(tmp_path, monkeypatch):
    s, layer = _session(tmp_path, [("mirror", {"segments": 6, "centre": [0.05, 0.02]})])
    n = _evaluations(s, layer, monkeypatch)
    cells = 96 * 96
    assert cells / 12 < n < 0.15 * cells, n  # one wedge of twelve, and a border for the bilinear reads


def test_a_warp_that_reads_most_spots_asks_at_every_point(tmp_path, monkeypatch):
    s, layer = _session(tmp_path, [("twirl", {"angle": 2.0, "radius": 0.6})])
    assert _evaluations(s, layer, monkeypatch) == 96 * 96


def test_repeat_two_by_two_asks_the_network_about_a_quarter_of_the_grid(tmp_path, monkeypatch):
    s, layer = _session(tmp_path, [("repeat", {"size": 0.75})])
    assert s.doc.layers[0].transform.scale == pytest.approx(2 / 3)  # so a tile is half the canvas: 2 x 2
    n = _evaluations(s, layer, monkeypatch)
    cells = 96 * 96
    assert cells / 4 <= n < 0.3 * cells, n  # one tile of four, and a border for the bilinear reads
