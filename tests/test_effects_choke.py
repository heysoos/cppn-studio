import torch

from cppn_studio.effects import registry
from cppn_studio.effects.base import resolve

from test_effects import space_for


def run(params, x):
    mod = registry.effects()["choke"]
    return mod.apply(x, resolve(mod.SPEC, params, space_for(x.shape[1], x.shape[0])))


def square(n=200, side=80):
    """An opaque white square (0.4 of the short side) on transparent, premultiplied."""
    x = torch.zeros(n, n, 4)
    a, b = (n - side) // 2, (n + side) // 2
    x[a:b, a:b] = 1.0
    return x


def test_spread_grows_and_choke_shrinks():
    x = square()
    plain = run({"amount": 0.0}, x)[..., 3].sum()
    spread = run({"amount": 0.02}, x)[..., 3].sum()
    choked = run({"amount": -0.02}, x)[..., 3].sum()
    assert spread > plain + 100 and choked < plain - 100


def test_spread_moves_a_straight_edge_by_the_amount():
    x = square()
    out = run({"amount": 0.02, "smooth": 0.004}, x)  # 4 px
    row = out[100, :, 3]
    left = 60  # first opaque column of the square
    assert row[left - 4 + 1] > 0.5 and row[left - 4 - 2] < 0.5


def test_default_rounds_the_corner():
    x = square()
    out = run({}, x)
    assert out[60, 60, 3] < 0.5  # the square's corner pixel
    assert out[100, 100, 3] > 0.99


def test_colour_stays_unpremultiplied_consistent():
    x = square()
    x[..., :3] *= torch.tensor([1.0, 0.5, 0.25])
    out = run({"amount": 0.01}, x)
    assert (out[..., :3] <= out[..., 3:] + 1e-6).all()
    inside = out[100, 100]
    assert abs(inside[1] / inside[3] - 0.5) < 1e-3


def test_empty_stays_empty():
    assert run({}, torch.zeros(40, 40, 4)).abs().max() == 0


def half(n=200):
    x = torch.zeros(n, n, 4)
    x[:, : n // 2] = 1.0
    return x


def crossing(row: torch.Tensor) -> float:
    """Where (in pixel-edge coordinates) the alpha, falling left to right, crosses 0.5."""
    i = int((row >= 0.5).nonzero().max())
    lo, hi = float(row[i]), float(row[i + 1])
    return i + 0.5 + (lo - 0.5) / (lo - hi)


def test_straight_edge_moves_by_amount_at_default_smooth():
    x = half()
    for amount in (0.02, 0.01, -0.01, -0.02):
        out = run({"amount": amount}, x)  # 200 px per unit of size here
        row = out[100, :, 3]
        assert row[150:].abs().max() == 0, amount  # the empty side stays empty
        assert (row[:50] - 1).abs().max() < 1e-6, amount  # the full side stays full
        assert abs(crossing(row) - (100 + amount * 200)) < 1.0, amount


def test_large_spread_does_not_fill_empty_space():
    out = run({"amount": 0.05, "smooth": 0.001}, half())
    assert out[100, 150:, 3].abs().max() == 0
