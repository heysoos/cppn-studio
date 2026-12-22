"""The Map goal prototype: each feature reads what it says, and the score follows direction and reach."""

import math

import pytest
import torch

from cppn_studio.document.model import Objective
from cppn_studio.train import maps as M

N = 64


def grey(y):
    return torch.stack([y, y, y, torch.ones_like(y)], -1)


X = (torch.arange(N) + 0.5).expand(N, N) / N
Y = X.T


def test_edges_peak_on_the_step():
    e = M.feature(grey((X > 0.5).float()), "edges", 0.02)
    assert abs(int(e[32].argmax()) - 31.5) <= 1 and e[32, 5] < 0.01


def test_detail_is_where_the_texture_is():
    d = M.feature(grey(0.5 + 0.4 * torch.sin(X * 100) * (Y > 0.5)), "detail", 0.02)
    assert d[52].mean() > 10 * d[10].mean()


def test_direction_of_stripes():
    a, b = (M.feature(grey(0.5 + 0.4 * torch.sin(40 * c)), "direction", 0.02) for c in (X, Y))
    assert a[0, 32, 32] > 0 > b[0, 32, 32]


def test_colour_is_closest_at_its_own_hue():
    red, cyan = torch.tensor([[[1.0, 0, 0, 1]]]), torch.tensor([[[0, 1.0, 1, 1]]])
    assert M.feature(red, "colour") == pytest.approx(1) and M.feature(cyan, "colour") == pytest.approx(-1)


@pytest.mark.parametrize("reach", ["global", "local"])
def test_score_signs(reach):
    pic = grey(0.5 + 0.4 * torch.sin(9 * X) * torch.cos(7 * Y))
    o = Objective(id="m", kind="map", map_to="brightness", map_reach=reach, map_floor=0.0)
    t = M.target_maps(pic, o)
    assert M.score(pic, t, o, sign=1.0)[0] > 0.98
    flipped = grey(1 - pic[..., 0])
    assert M.score(flipped, t, o, sign=1.0)[0] < -0.98 and M.score(flipped, t, o, sign=None)[0] > 0.9


def test_local_ignores_flat_target():
    target = 0.5 + 0.4 * torch.sin(40 * X) * (Y > 0.5)
    r, votes = M.local_correlation(target, torch.rand(N, N), 3.0)
    assert votes[:16].sum() < 1e-3


def test_faint_map_scores_low_only_with_the_floor():
    t = X
    assert M.correlation(t, 0.001 * t) > 0.98 and M.correlation(t, 0.001 * t, floor=0.05) < 0.05


@pytest.mark.parametrize("kind", M.FEATURES)
def test_gradients_are_finite(kind):
    rgba = torch.full((32, 32, 4), 0.5, requires_grad=True)
    noise = torch.rand(32, 32, 4)
    M.feature(rgba * noise, kind).sum().backward()
    assert torch.isfinite(rgba.grad).all() and rgba.grad.abs().sum() > 0
    assert math.isfinite(float(M.feature(torch.zeros(32, 32, 4), kind).sum()))
