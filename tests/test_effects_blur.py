"""The Blur group: Blur, Painterly, Sharpen."""

import math

import pytest
import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, reach_of, resolve

from effect_helpers import ref_image, space_for


def run(kind, params, x, space=None, soft=False):
    mod = registry.effects()[kind]
    space = space or space_for(x.shape[1], x.shape[0])
    return mod.apply(x, resolve(mod.SPEC, params, space), soft)


def noise(h=48, w=64, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x


def grey(v, h=24, w=32):
    x = torch.zeros(h, w, 4)
    x[...] = torch.tensor([v, v, v, 1.0])
    return x


def step(lo, hi, h=24, w=32):
    x = grey(lo, h, w)
    x[:, w // 2 :, :3] = hi
    return x


# ---------------------------------------------------------------- blur


def test_blur_keeps_constant():
    mod = registry.effects()["blur"]
    x = torch.zeros(20, 30, 4) + torch.tensor([0.2, 0.3, 0.1, 0.6])
    out = mod.apply(x, {"radius": 3.0})
    assert (out - x).abs().max() < 1e-5


def test_blur_keeps_energy():
    mod = registry.effects()["blur"]
    space = space_for(64, 64)
    x = torch.zeros(64, 64, 4)
    x[32, 32] = 1.0
    out = mod.apply(x, resolve(mod.SPEC, {"radius": 0.02}, space))
    assert out[..., 3].sum().item() == pytest.approx(1.0, abs=1e-3)


def test_blur_reach():
    mod = registry.effects()["blur"]
    assert reach_of(mod.REACH, {"radius": 0.02}) == pytest.approx(0.06)


def _blur_kernel(sigma: float) -> torch.Tensor:
    """Blur's 1-D kernel by its rule: n = ceil(3 sigma) integer taps up to 16 a side; past that, 16 taps a
    side at a stride of n / 16, each split between the two pixels around it by linear interpolation."""
    n, K = max(1, math.ceil(3 * sigma)), 16
    k = torch.zeros(2 * n + 1, dtype=torch.float64)
    if n <= K:
        for i in range(-n, n + 1):
            k[i + n] = math.exp(-i * i / (2 * sigma * sigma))
    else:
        for i in range(-K, K + 1):
            t = i * n / K
            w = math.exp(-t * t / (2 * sigma * sigma))
            f = math.floor(t)
            a = t - f
            k[f + n] += w * (1 - a)
            if a > 0:
                k[f + 1 + n] += w * a
    return (k / k.sum()).float()


def _conv_clamped(x: torch.Tensor, k: torch.Tensor, dim: int) -> torch.Tensor:
    """Each pixel the weighted sum of its neighbours along `dim`, edges repeated."""
    n = (len(k) - 1) // 2
    size = x.shape[dim]
    out = torch.zeros_like(x)
    for j in range(-n, n + 1):
        idx = (torch.arange(size) + j).clamp(0, size - 1)
        out += k[j + n] * x.index_select(dim, idx)
    return out


@pytest.mark.parametrize("sigma", [4.0, 5.3, 20.0, 41.7])
def test_blur_kernel_rule(sigma):
    """Up to 16 taps a side the blur is a plain gaussian; past that its cost stays bounded (33 taps)."""
    mod = registry.effects()["blur"]
    x = ref_image()
    want = _conv_clamped(_conv_clamped(x, _blur_kernel(sigma), 1), _blur_kernel(sigma), 0)
    got = mod.apply(x, {"radius": sigma})
    assert (got - want).abs().max() < 1e-5


# ---------------------------------------------------------------- painterly


def test_painterly_keeps_a_constant_picture():
    x = torch.zeros(48, 64, 4) + torch.tensor([0.2, 0.3, 0.1, 0.6])
    for soft in (False, True):
        assert (run("painterly", {"radius": 0.2}, x, soft=soft) - x).abs().max() < 1e-5


def test_painterly_keeps_edges_that_blur_would_soften():
    x = torch.zeros(48, 64, 4)
    x[..., 3] = 1.0
    x[:, 32:, :3] = 1.0  # a hard step from black to white
    out = run("painterly", {"radius": 0.15}, x)  # 7 px
    blurred = run("blur", {"radius": 0.05}, x)
    row = 24
    assert (out[row, 28:36, 0] - x[row, 28:36, 0]).abs().max() < 0.02
    assert (blurred[row, 28:36, 0] - x[row, 28:36, 0]).abs().max() > 0.2


def test_painterly_flattens_noise():
    x = noise()
    out = run("painterly", {"radius": 0.1}, x)
    assert out[..., :3].std() < 0.8 * x[..., :3].std()


def test_painterly_soft_is_close_to_hard_and_has_gradients_through_the_choice():
    x = noise().requires_grad_(True)
    hard = run("painterly", {"radius": 0.1}, x)
    soft = run("painterly", {"radius": 0.1}, x, soft=True)
    assert (hard - soft).abs().mean() < 0.05
    soft.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_painterly_large_radius_is_bounded():
    """Far past six taps a side the taps spread out, so the cost stays bounded and the reach is kept."""
    mod = registry.effects()["painterly"]
    space = Space(space_for(96, 96).region, Transform(scale=3.0))
    p = resolve(mod.SPEC, {"radius": 0.05}, space)
    assert p["radius"] > 6
    base = noise(96, 96)
    bumped = base.clone()
    bumped[48, 48] = torch.tensor([0.5, 0.5, 0.5, 1.0])
    diff = (mod.apply(base, p) - mod.apply(bumped, p)).abs().amax(-1)
    ys, xs = torch.nonzero(diff > 1e-6, as_tuple=True)
    assert torch.maximum((ys - 48).abs(), (xs - 48).abs()).max().item() <= math.ceil(p["radius"]) + 1


# ---------------------------------------------------------------- sharpen


def test_sharpen_constant_unchanged():
    x = grey(0.4)
    assert (run("sharpen", {}, x) - x).abs().max() < 1e-5


def test_sharpen_overshoots_bright_side_of_step():
    x = step(0.5, 0.8)
    out = run("sharpen", {"amount": 1.0, "radius": 0.02}, x)
    assert out[12, 16, 0] > 0.8 + 0.01
    assert out[12, 15, 0] < 0.5 - 0.01
    assert (out[..., :3] <= out[..., 3:] + 1e-6).all()
