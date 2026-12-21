"""Structure (SSIM) treats light and dark the same way: black text trains as well as white text.

Where the target is transparent, the layer's own picture stands behind it (held fixed), so edges are
the text against what the layer draws, not against a made-up black. Brightness is compared the same
way at every level, with no dead zone near black."""

import torch

from cppn_studio.train import losses as L

N = 48


def _text(colour: float) -> torch.Tensor:
    """A target (H, W, 4): a bar of `colour`, opaque, on a transparent ground stored as black."""
    t = torch.zeros(N, N, 4)
    t[20:28, 8:40, :3] = colour
    t[20:28, 8:40, 3] = 1.0
    return t


def _pull(level: float, target: torch.Tensor):
    """The loss and the gradient size for a flat output of brightness `level`."""
    out = torch.full((N, N, 3), level, requires_grad=True)
    loss = L.structure_loss(out, target, target[..., 3])
    loss.backward()
    return float(loss.detach()), float(out.grad.norm())


def test_black_text_and_white_text_pull_the_same_on_a_grey_layer():
    black, white = _pull(0.5, _text(0.0)), _pull(0.5, _text(1.0))
    assert black[1] > 0
    assert abs(black[0] - white[0]) < 1e-4 * max(black[0], 1)
    assert abs(black[1] - white[1]) < 1e-3 * black[1]


def test_black_on_light_pulls_as_white_on_dark():
    black, white = _pull(0.8, _text(0.0)), _pull(0.2, _text(1.0))
    assert abs(black[0] - white[0]) < 1e-4 * max(black[0], 1)
    assert abs(black[1] - white[1]) < 1e-3 * black[1]


def test_nothing_pulls_far_from_the_text():
    out = torch.rand(N, N, 3, generator=torch.Generator().manual_seed(1)).requires_grad_()
    target = _text(0.0)
    L.structure_loss(out, target, target[..., 3]).backward()
    far = out.grad.abs().sum(-1)
    assert float(far[:8].max()) == 0.0 and float(far[40:].max()) == 0.0
    assert float(far[20:28].max()) > 0


def test_an_opaque_target_is_compared_as_it_is():
    g = torch.Generator().manual_seed(2)
    out, target = torch.rand(N, N, 3, generator=g), torch.rand(N, N, 3, generator=g)
    rgba = torch.cat([target, torch.ones(N, N, 1)], -1)
    assert torch.allclose(L.structure_loss(out, rgba, rgba[..., 3]), L.image_loss(out, target, "ssim", weight=rgba[..., 3]))


def test_brightness_pulls_the_same_near_black_as_near_white():
    def grad(level, aim):
        a = torch.full((N, N), level, requires_grad=True)
        (1 - L.ssim(a, torch.full((N, N), aim))).backward()
        return float(a.grad.abs().sum())

    dark, light = grad(0.4, 0.0), grad(0.6, 1.0)
    assert dark > 0
    assert abs(dark - light) < 1e-3 * dark
