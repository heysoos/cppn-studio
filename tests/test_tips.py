"""Brush tips: a stroke is stamped dabs of a tip (shape, hardness, angle, roundness, spacing, scatter).

Opacity caps the stroke and Flow is per dab. The hard and soft round tips paint what the old
distance-to-a-line brush painted, so masks look the same. The canvas preview (frontend
render/tips.ts) stamps the same dabs: tests/fixtures/strokes.json holds the engine's coverage for
every preset tip, and both sides check themselves against it.
"""

import json
import math
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cppn_studio.app.session import CommandError, Session
from cppn_studio.paint import tips
from cppn_studio.paint.brush import paint_grey, stroke_coverage

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "strokes.json"
POLYLINE = [[6.0, 20.0], [14.0, 9.0], [25.0, 8.5], [31.0, 22.0], [42.0, 25.0]]


def _within_a_pixel(new: torch.Tensor, old: torch.Tensor, slack: float = 2 / 255) -> None:
    """Every value of `new` lies within the range of `old` over that pixel and its neighbours."""
    hi = F.max_pool2d(old[None, None], 3, stride=1, padding=1)[0, 0]
    lo = -F.max_pool2d(-old[None, None], 3, stride=1, padding=1)[0, 0]
    worst = float(torch.maximum(new - hi, lo - new)[1:-1, 1:-1].max())  # the border has no neighbours outside
    assert worst <= slack, f"off by {worst:.4f} beyond a pixel's neighbours"


@pytest.mark.parametrize("radius", [1.5, 4.0, 11.0, 37.0])
@pytest.mark.parametrize("name", ["hard", "soft"])
def test_round_tips_paint_what_the_line_brush_painted(name, radius):
    preset = tips.PRESETS[name]
    points = [[p[0] * 3 + 20, p[1] * 3 + 10] for p in POLYLINE]
    height, width = 140, 180
    old = stroke_coverage(height, width, points, radius, 1 - preset["tip"].hardness)
    new = tips.stamp_coverage(height, width, points, radius, preset["tip"], preset["flow"], seed=0)
    _within_a_pixel(new, old)
    single = [[90.0, 70.0]]
    _within_a_pixel(tips.stamp_coverage(height, width, single, radius, preset["tip"], 1.0), stroke_coverage(height, width, single, radius, 1 - preset["tip"].hardness))


def test_a_huge_hard_brush_keeps_its_edge_within_a_pixel():
    tip = tips.PRESETS["hard"]["tip"]
    points = [[100.0, 600.0], [1900.0, 700.0]]
    window = (0, 0, 2000, 1400)
    old = stroke_coverage(1400, 2000, points, 650.0, 0.0, window=window)
    new = tips.stamp_coverage(1400, 2000, points, 650.0, tip, 1.0, seed=0, window=window)
    _within_a_pixel(new, old)


def test_flow_builds_up_and_opacity_caps_the_stroke():
    tip = tips.PRESETS["soft"]["tip"]
    there_and_back = [[10.0, 20.0], [50.0, 20.0], [10.0, 20.0], [50.0, 20.0]]
    full = tips.stamp_coverage(40, 60, there_and_back, 8.0, tip, 1.0)
    assert float(full.max()) <= 1.0 and float(full[20, 30]) > 0.98
    once = tips.stamp_coverage(40, 60, [[10.0, 20.0], [50.0, 20.0]], 8.0, tip, 0.1)
    twice = tips.stamp_coverage(40, 60, there_and_back, 8.0, tip, 0.1)
    assert 0.05 < float(once[20, 30]) < float(twice[20, 30]) < float(full[20, 30])
    assert float(twice.max()) <= float(full.max()) + 1e-6  # flow never paints past the tip itself
    grey = np.zeros((40, 60), np.uint8)
    capped = paint_grey(grey, there_and_back, 8.0, 0.0, 0.4, 1.0, tip=tip, flow=1.0)
    assert 100 <= capped.max() <= round(0.4 * 255)


def test_roundness_and_angle_shape_the_dab():
    flat = tips.Tip(hardness=1.0, roundness=0.25, angle=0.0)
    dot = tips.stamp_coverage(60, 60, [[30.0, 30.0]], 20.0, flat, 1.0)
    assert float(dot[30, 12]) == 1 and float(dot[30, 48]) == 1  # wide across
    assert float(dot[22, 30]) == 0 and float(dot[38, 30]) == 0  # thin up and down
    turned = tips.stamp_coverage(60, 60, [[30.0, 30.0]], 20.0, tips.Tip(hardness=1.0, roundness=0.25, angle=90.0), 1.0)
    assert float(turned[12, 30]) == 1 and float(turned[30, 12]) == 0
    # a flat tip drawn along its width is thin; drawn across it, wide
    along = tips.stamp_coverage(60, 60, [[10.0, 30.0], [50.0, 30.0]], 8.0, flat, 1.0)
    across = tips.stamp_coverage(60, 60, [[30.0, 10.0], [30.0, 50.0]], 8.0, flat, 1.0)
    assert float(along[30, :].sum()) > float(across[30, :].sum())
    assert float(along[:, 30].sum()) < float(across[:, 30].sum())


def test_scatter_and_spatter_follow_the_seed():
    for name in ("spatter", "chalk"):
        p = tips.PRESETS[name]
        a = tips.stamp_coverage(40, 60, [[10.0, 20.0], [50.0, 20.0]], 8.0, p["tip"], p["flow"], seed=7)
        b = tips.stamp_coverage(40, 60, [[10.0, 20.0], [50.0, 20.0]], 8.0, p["tip"], p["flow"], seed=7)
        c = tips.stamp_coverage(40, 60, [[10.0, 20.0], [50.0, 20.0]], 8.0, p["tip"], p["flow"], seed=8)
        assert torch.equal(a, b) and not torch.equal(a, c)
        assert 0 < float(a.mean()) < float(tips.stamp_coverage(40, 60, [[10.0, 20.0], [50.0, 20.0]], 8.0, tips.Tip(), 1.0).mean())
    scattered = tips.Tip(scatter=1.0, spacing=0.5)
    away = tips.stamp_coverage(60, 80, [[10.0, 30.0], [70.0, 30.0]], 4.0, scattered, 1.0, seed=1)
    assert float(away[:24].sum() + away[37:].sum()) > 0  # dabs land off the line


def test_a_tip_reads_and_checks_its_fields():
    tip = tips.tip_from_json({"shape": "chalk", "hardness": 0.5, "angle": 30, "roundness": 0.5, "spacing": 0.2, "scatter": 0.1})
    assert tip == tips.Tip("chalk", 0.5, 30.0, 0.5, 0.2, 0.1)
    assert tips.tip_from_json({}) == tips.Tip()
    for bad in ({"shape": "star"}, {"hardness": 2}, {"roundness": 0}, {"spacing": 0}, {"scatter": -1}, {"angle": float("nan")}):
        with pytest.raises(ValueError):
            tips.tip_from_json(bad)


def test_every_preset_matches_the_shared_fixture():
    fixture = _fixture()
    assert {k: {"tip": tips.tip_to_json(v["tip"]), "flow": v["flow"]} for k, v in tips.PRESETS.items()} == fixture["presets"]
    for name, preset in tips.PRESETS.items():
        cov = tips.stamp_coverage(fixture["height"], fixture["width"], fixture["points"], fixture["radius"], preset["tip"], preset["flow"], seed=fixture["seed"])
        got = (cov * 255).round().to(torch.int32).flatten().tolist()
        diff = np.abs(np.asarray(got) - np.asarray(fixture["coverage"][name]))
        assert diff.max() <= 1, name


def _fixture() -> dict:
    if os.environ.get("CPPN_WRITE_FIXTURES") == "1":  # regenerate after changing a tip on purpose
        data = {"width": 48, "height": 32, "radius": 4.5, "seed": 3, "points": POLYLINE, "presets": {}, "coverage": {}}
        for name, preset in tips.PRESETS.items():
            data["presets"][name] = {"tip": tips.tip_to_json(preset["tip"]), "flow": preset["flow"]}
            cov = tips.stamp_coverage(32, 48, POLYLINE, 4.5, preset["tip"], preset["flow"], seed=3)
            data["coverage"][name] = (cov * 255).round().to(torch.int32).flatten().tolist()
        FIXTURE_PATH.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    return json.loads(FIXTURE_PATH.read_text())


# --- through the paint command --------------------------------------------------------------


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.apply({"op": "set_canvas", "props": {"width_px": 300, "height_px": 200}})
    s.apply({"op": "set_net", "id": s.doc.layers[0].id, "props": {"widths": [16, 8], "z_dim": 4}})
    s.new_history()
    return s


def _mask(s) -> np.ndarray:
    return s.ctx.assets.image(s.doc.layers[0].mask.asset)[..., 0].astype(np.int32)


@pytest.mark.parametrize("name,feather", [("hard", 0.0), ("soft", 1.0)])
def test_a_mask_painted_with_a_round_tip_looks_as_it_did(session, name, feather):
    layer_id = session.doc.layers[0].id
    stroke = {"op": "paint", "id": layer_id, "on": "mask", "points": [[-0.6, 0.1], [0.0, -0.3], [0.6, 0.2]], "size": 0.4, "opacity": 1.0, "erase": True}
    session.apply({**stroke, "feather": feather})
    old = torch.as_tensor(_mask(session), dtype=torch.float32) / 255
    session.undo()
    p = tips.PRESETS[name]
    session.apply({**stroke, "tip": tips.tip_to_json(p["tip"]), "flow": p["flow"], "seed": 5})
    new = torch.as_tensor(_mask(session), dtype=torch.float32) / 255
    _within_a_pixel(new, old, slack=3 / 255)
    session.undo()
    assert session.doc.layers[0].mask is None


def test_the_eraser_removes_pixels_with_any_tip(session):
    session.apply({"op": "add_pixels"})
    paint = lambda: session.doc.layers[-1]  # noqa: E731
    base = {"op": "paint", "id": paint().id, "on": "layer", "points": [[0.0, 0.0]], "size": 0.6, "colour": "#ff0000"}
    session.apply({**base, "tip": {"shape": "round", "hardness": 1}})
    centre = lambda: session.ctx.assets.image(paint().asset)[tuple(s // 2 for s in session.ctx.assets.image(paint().asset).shape[:2])]  # noqa: E731
    assert centre()[3] == 255 and centre()[0] == 255
    session.apply({**base, "erase": True, "tip": tips.tip_to_json(tips.PRESETS["airbrush"]["tip"]), "flow": 1.0})
    assert centre()[3] == 0


def test_a_stroke_with_a_bad_tip_is_refused(session):
    with pytest.raises(CommandError):
        session.apply({"op": "paint", "id": session.doc.layers[0].id, "on": "mask", "points": [[0, 0]], "size": 0.3, "tip": {"shape": "star"}})
    with pytest.raises(CommandError):
        session.apply({"op": "paint", "id": session.doc.layers[0].id, "on": "mask", "points": [[0, 0]], "size": 0.3, "tip": {}, "flow": float("nan")})


def test_a_tips_angle_follows_a_rotated_layer(session):
    from cppn_studio.composite.compositor import composite_region
    from cppn_studio.net.coords import canvas_region

    paint = session.apply({"op": "add_pixels"})
    session.apply({"op": "set_layer", "id": paint, "props": {"transform": {"rotation": 1.5707963}}})
    flat = {"shape": "round", "hardness": 1, "roundness": 0.2, "angle": 0}
    session.apply({"op": "paint", "id": paint, "on": "layer", "points": [[0.0, 0.0]], "size": 0.8, "tip": flat, "colour": "#ffffff"})
    only = type(session.doc)(session.doc.canvas, [session.doc.layers[-1]])
    alpha = composite_region(only, canvas_region(session.doc.canvas, 60, 40), session.ctx)[..., 3]
    assert float(alpha[20, 30 - 6]) > 0.9 and float(alpha[20, 30 + 6]) > 0.9  # wide across the canvas, as drawn
    assert float(alpha[20 - 6, 30]) < 0.1 and float(alpha[20 + 6, 30]) < 0.1  # thin up and down


# --- the fast stamper paints what one dab at a time painted ----------------------------------


def _one_dab_at_a_time(height, width, points, radius, tip, flow, seed=0, window=None):
    """The original stamper: each dab's whole square, one after another."""
    x0, y0, x1, y1 = window or (0, 0, width, height)
    flow = min(1.0, max(0.0, float(flow)))
    pad = math.ceil(radius * (1.1 if tip.shape == "spatter" else 1.0)) + 2
    side = 2 * pad + 1
    cover = torch.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), dtype=torch.float32)
    grid = torch.arange(side, dtype=torch.float32)
    for i, (cx, cy) in enumerate(tips.dab_centres(points, radius, tip, seed)):
        ix, iy = math.floor(cx) - pad, math.floor(cy) - pad
        bx, by = ix - x0 + pad, iy - y0 + pad
        if bx + side <= 0 or by + side <= 0 or bx >= cover.shape[1] or by >= cover.shape[0]:
            continue
        dx = (grid + ix + 0.5 - cx)[None, :].expand(side, side)
        dy = (grid + iy + 0.5 - cy)[:, None].expand(side, side)
        c = tips.dab_coverage(dx, dy, radius, tip, i, seed)
        sx0, sy0 = max(0, -bx), max(0, -by)
        sx1, sy1 = min(side, cover.shape[1] - bx), min(side, cover.shape[0] - by)
        c = c[sy0:sy1, sx0:sx1]
        part = cover[by + sy0 : by + sy1, bx + sx0 : bx + sx1]
        if flow >= 1:
            part.copy_(torch.maximum(part, c))
        else:
            part += flow * (c - part).clamp(min=0)
    out = cover[pad : pad + y1 - y0, pad : pad + x1 - x0]
    if tip.shape == "chalk":
        ys = torch.arange(y0, y1, dtype=torch.float32) + 0.5
        xs = torch.arange(x0, x1, dtype=torch.float32) + 0.5
        py, px = torch.meshgrid(ys, xs, indexing="ij")
        out = out * tips.chalk_grain(px, py, (float(points[0][0]), float(points[0][1])), radius, seed)
    return out


@pytest.mark.parametrize("name", list(tips.PRESETS))
@pytest.mark.parametrize("radius", [0.6, 3.0, 9.5, 31.0])
def test_the_stamper_paints_what_one_dab_at_a_time_painted(name, radius):
    p = tips.PRESETS[name]
    # off the raster at both ends, so dabs are cut by its edges and the window's
    points = [[p[0] * 3 - 20, p[1] * 3 - 15] for p in POLYLINE] + [[150.0, 120.0], [175.0, 60.0]]
    height, width = 100, 160
    for tip, flow in ((p["tip"], p["flow"]), (p["tip"], 0.3), (replace(p["tip"], angle=33.0), 1.0)):
        window = tips.stroke_window(height, width, points, radius, tip)
        for w in (window, None, (40, 10, 90, 70)) if flow == p["flow"] else (window,):
            new = tips.stamp_coverage(height, width, points, radius, tip, flow, seed=5, window=w)
            old = _one_dab_at_a_time(height, width, points, radius, tip, flow, seed=5, window=w)
            assert new.shape == old.shape
            assert float((new - old).abs().max()) <= 1e-4, (name, radius, flow, w)
