"""An image goal's mix of pixels, gradient and Laplacian: what each term sees, that one at 0 is not
worked out, that it trains wherever a step looks, and what a file with one needs."""

import json

import pytest
import torch
from test_training_logic import IMG, Run

from cppn_studio.app.session import CommandError
from cppn_studio.document.model import Canvas, CPPNLayer, Document, NetworkSpec, Objective, TrainSpec
from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.train import edges as E
from cppn_studio.train import losses as L
from cppn_studio.train import maps as M
from cppn_studio.train.trainer import picture_bytes, pointwise, trains

N = 64
X = ((torch.arange(N) + 0.5) / N).expand(N, N)
PIC = torch.stack([0.5 + 0.4 * torch.sin(9 * X) * torch.cos(7 * X.T), X, X.T], -1)
STEP = (X > 0.5).float()[..., None]
MID = (slice(16, 48), slice(16, 48))  # clear of the border, where edges repeat


def both(diff, g=1.0, lap=1.0, target=PIC, sigma=1.5, error="squared", detail=1.0, scales=1, weight=None):
    gains = E.gains(target, weight, sigma, error, detail, scales, g > 0, lap > 0, False)
    return E.loss(diff, weight, sigma, error, detail, scales, g, lap, gains)


# ---- what the terms see


@pytest.mark.parametrize("mix", [(1, 0), (0, 1), (1, 1)])
@pytest.mark.parametrize("error", ["squared", "absolute"])
def test_equal_pictures_and_a_level_shift_cost_nothing_and_a_moved_edge_does(mix, error):
    assert both(PIC - PIC, *mix, error=error) == pytest.approx(0, abs=1e-6)
    assert both(torch.full_like(PIC, 0.3), *mix, error=error) == pytest.approx(0, abs=1e-4)
    assert both(STEP.roll(4, 1) - STEP, *mix, target=STEP, error=error) > 0.01


def test_a_ramp_has_a_gradient_and_no_laplacian():
    d = E.derivatives((X * 0.5)[None], 2.0, True, True)[0]
    across, down, laplacian = (p[MID] for p in d)
    assert across.mean() == pytest.approx(2.0 * 0.5 / N, rel=0.05)  # in units of sigma
    assert down.abs().max() < 1e-5 and laplacian.abs().max() < 1e-5


def test_one_pass_of_each_kind_gives_what_the_filters_one_by_one_give():
    got = E.derivatives(PIC.permute(2, 0, 1), 2.0, True, True)
    p = PIC.permute(2, 0, 1)
    assert torch.allclose(got[:, 0], 2 * M._filter(p, 2.0, dx=1), atol=1e-5)
    assert torch.allclose(got[:, 1], 2 * M._filter(p, 2.0, dy=1), atol=1e-5)
    assert torch.allclose(got[:, 2], 4 * (M._filter(p, 2.0, dx=2) + M._filter(p, 2.0, dy=2)), atol=1e-5)
    assert torch.allclose(E.derivatives(p, 2.0, True, False)[:, :2], got[:, :2], atol=1e-6)
    assert torch.allclose(E.derivatives(p, 2.0, False, True)[:, 0], got[:, 2], atol=1e-6)


def test_filtering_the_difference_is_filtering_both():
    a, b = PIC.permute(2, 0, 1), PIC.flip(0).permute(2, 0, 1)
    apart = E.derivatives(a, 1.5, True, True) - E.derivatives(b, 1.5, True, True)
    assert torch.allclose(E.derivatives(a - b, 1.5, True, True), apart, atol=1e-5)


def test_a_wide_edge_size_reads_a_smaller_copy_to_much_the_same_answer():
    big = torch.nn.functional.interpolate(PIC.permute(2, 0, 1)[None], scale_factor=4, mode="bilinear")[0].permute(1, 2, 0)
    small, _, sigma = E._shrunk(big.permute(2, 0, 1), None, 9.0)
    assert small.shape[-1] < 256 / 3 and sigma < 4
    exact = E.derivatives(big.permute(2, 0, 1), 9.0, True, False).pow(2).mean()
    got = E._sizes(big, None, 9.0, "squared", True, False)[0] / 2  # across and down added, not averaged
    assert float(got) == pytest.approx(float(exact), rel=0.1)


@pytest.mark.parametrize("target", [torch.full((N, N, 3), 0.4), torch.zeros(N, N, 3)])
def test_a_flat_target_stays_finite(target):
    out = (target + 0.1 * PIC).requires_grad_()
    loss = both(out - target, target=target)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(out.grad).all()


def test_tiny_pictures_wide_edges_blurred_copies():
    tiny = torch.rand(8, 8, 3)
    assert torch.isfinite(both(tiny, target=tiny, sigma=20.0, detail=0.3, scales=4, weight=torch.rand(8, 8)))


# ---- in a run


def spied(monkeypatch):
    calls = []
    real = E._sizes
    monkeypatch.setattr(E, "_sizes", lambda *a: calls.append(a[-2:]) or real(*a))
    return calls


@pytest.mark.parametrize("metric", ["mse", "luma", "ssim"])
def test_a_term_at_zero_is_never_worked_out(tmp_path, monkeypatch, metric):
    def refuse(*a, **k):
        raise AssertionError("worked out at 0")

    calls = spied(monkeypatch)
    Run(tmp_path / "a", objectives=[{**IMG, "metric": metric}]).check()
    assert calls == []
    monkeypatch.setattr(L, "image_loss", refuse)
    monkeypatch.setattr(L, "structure_loss", refuse)
    Run(tmp_path / "b", objectives=[{**IMG, "metric": metric, "mix_pixels": 0, "mix_gradient": 1}]).check()
    assert set(calls) == {(True, False)}
    calls.clear()
    Run(tmp_path / "c", objectives=[{**IMG, "metric": metric, "mix_pixels": 0, "mix_laplacian": 1}]).check()
    assert set(calls) == {(False, True)}


def test_the_balance_is_worked_out_once_a_run(tmp_path, monkeypatch):
    count = []
    real = E.gains
    monkeypatch.setattr(E, "gains", lambda *a, **k: count.append(1) or real(*a, **k))
    Run(tmp_path, objectives=[{**IMG, "mix_gradient": 1}], train={"sampling": "patches"}).check()
    assert len(count) == 1


@pytest.mark.parametrize("sampling", ["grid", "area", "scatter", "patches"])
@pytest.mark.parametrize("props", [{"mix_gradient": 1}, {"mix_pixels": 0, "mix_gradient": 0.5, "mix_laplacian": 2, "metric": "luma", "match_contrast": True}, {"mix_laplacian": 1, "metric": "ssim", "error": "absolute", "scales": 3}, {"mix_gradient": 1, "channels": "rb", "detail": 0.4}])
def test_it_trains(tmp_path, props, sampling):
    run = Run(tmp_path, objectives=[{**IMG, **props}], train={"sampling": sampling}, rgba=True)
    run.check()
    assert run.moved()


def test_a_cut_out_has_no_edge_of_its_own(tmp_path):
    """The layer right where the target is, and anything around it: nothing to learn."""
    run = Run(tmp_path, objectives=[{**IMG, "mix_pixels": 0, "mix_gradient": 1, "mix_laplacian": 1}], train={"sampling": "grid"}, rgba=True)
    t, o = run.trainer, run.spec.objectives[0]
    target = t._target(o, N, N)
    inside = (target[..., 3:4] > 0.5).float()
    made = inside * target[..., :3] + (1 - inside) * torch.rand(N, N, 3)
    rgba = torch.cat([made, torch.ones(N, N, 1)], -1)
    assert float(t._loss(o, rgba, None, None)) < 1e-3


def test_every_slider_at_zero_asks_for_nothing(tmp_path):
    zero = {**IMG, "mix_pixels": 0}
    with pytest.raises(CommandError, match="objective"):
        Run(tmp_path / "a", objectives=[zero])
    Run(tmp_path / "b", objectives=[zero, {**IMG, "id": "other"}]).check(("other",))
    Run(tmp_path / "c", objectives=[zero], net={"alpha": True}, rgba=True).check()  # its transparency still trains


def test_which_goals_need_the_grid_and_how_much_they_hold():
    plain, mixed = Objective(id="a", kind="image"), Objective(id="a", kind="image", mix_gradient=1)
    assert pointwise(plain) and not pointwise(mixed)
    assert pointwise(Objective(id="a", kind="image", channels="a", mix_gradient=1))
    assert pointwise(Objective(id="a", kind="style")) is False
    assert picture_bytes([mixed]) > picture_bytes([plain])
    assert not trains(Objective(id="a", kind="image", mix_pixels=0, channels="rgb"), CPPNLayer(id="l", name="l", net=NetworkSpec(alpha=True), z=[]))


# ---- what the card shows


def test_the_chart_and_the_edge_picture(tmp_path):
    run = Run(tmp_path, objectives=[{**IMG, "mix_gradient": 1}])
    s = run.session
    chart = s.objective_chart(run.layer_id, "img")
    assert [c["of"] for c in chart["series"]] == ["red", "green", "blue", "edges"]
    fine = s.objective_edges(run.layer_id, "img", 32)
    assert fine.shape == (32, 32)
    with pytest.raises(CommandError):
        s.objective_edges(run.layer_id, "nothing")


# ---- the document


@pytest.mark.parametrize("props", [{"mix_pixels": -1}, {"mix_gradient": 3}, {"mix_laplacian": float("nan")}, {"mix_size": 0}, {"mix_size": 0.2}])
def test_bad_values_are_refused(tmp_path, props):
    with pytest.raises(Exception, match="mix|edge size"):
        Run(tmp_path, objectives=[{**IMG, **props}])


def test_only_a_file_with_a_mix_needs_the_newer_schema():
    net = NetworkSpec(widths=[4])
    doc = Document(canvas=Canvas(64, 64), layers=[CPPNLayer(id="a", name="a", net=net, z=[0.0] * net.z_dim, train=TrainSpec())])
    goal = Objective(id="k", kind="image", source="original")
    doc.layers[0].train.objectives = [goal]

    def saved():
        text = doc_to_json(doc)
        assert doc_from_json(text) == doc
        data = json.loads(text)
        return data["schema"], [f for f in data["layers"][0]["train"]["objectives"][0] if f.startswith("mix_")]

    assert saved() == (9, [])
    goal.mix_gradient = 0.5
    assert saved()[0] == 14 and len(saved()[1]) == 4
    goal.mix_gradient = 0.0
    assert saved() == (9, [])
