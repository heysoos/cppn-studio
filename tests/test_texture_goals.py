"""Style and Detail goals: a texture scale and a colour amount for Style; a range of detail and
colour for Detail. Old documents, which have none of these, train as before."""

import pytest
import torch

from cppn_studio.document.model import Objective, TrainSpec
from cppn_studio.document.serialize import _validate_train
from cppn_studio.train import losses as L


def _noise(seed, h=64, w=64, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(h, w, 3, generator=g).to(device)


def test_new_settings_default_to_the_old_behaviour():
    o = Objective(id="a", kind="style")
    assert (o.style_scale, o.style_colour, o.band_low, o.band_high, o.spectrum_colour) == (1.0, 1.0, 0.0, 1.0, False)


def test_colour_amount_zero_leaves_only_brightness(device):
    img = _noise(0, device=device)
    grey = L.with_colour(img, 0.0)
    assert torch.allclose(grey[..., 0], grey[..., 1]) and torch.allclose(grey[..., 1], grey[..., 2])
    assert torch.allclose(grey[..., 0], L.luma(img), atol=1e-6)
    assert torch.equal(L.with_colour(img, 1.0), img)


def test_texture_scale_resizes_the_reference(device):
    img = _noise(1, 40, 60, device)
    assert L.scaled(img, 2.0).shape == (80, 120, 3)
    assert L.scaled(img, 0.5).shape == (20, 30, 3)
    assert L.scaled(img, 1.0) is img
    assert L.scaled(img, 0.01).shape[0] >= 16  # never smaller than VGG can read


def test_detail_range_only_compares_the_detail_inside_it(device):
    a = _noise(2, device=device)
    # the same picture with its finest detail blurred away: different only at the fine end
    f = torch.fft.fftfreq(64, device=device)
    keep = (f[:, None] ** 2 + f[None, :] ** 2).sqrt() < 0.4  # cycles per pixel: the finest detail goes
    blurred = torch.fft.ifft2(torch.fft.fft2(a.permute(2, 0, 1)) * keep).real.permute(1, 2, 0)
    target = L.radial_spectrum(a)
    whole = float(L.spectral_loss(blurred, target))
    coarse = float(L.spectral_loss(blurred, target, low=0.0, high=0.2))
    fine = float(L.spectral_loss(blurred, target, low=0.6, high=1.0))
    assert coarse < whole < fine


def test_detail_in_colour_compares_each_channel(device):
    a = _noise(3, device=device)
    swapped = a.clone()
    swapped[..., 0] = a[..., 0].flip(0).flip(1) * 0 + _noise(9, device=device)[..., 0].mean()  # red loses all its detail
    target = L.radial_spectrum(a, colour=True)
    assert target.shape == (3, 47)
    assert float(L.spectral_loss(a, target, colour=True)) < 1e-8
    assert float(L.spectral_loss(swapped, target, colour=True)) > 1e-3


@pytest.mark.parametrize(
    "props",
    [
        {"kind": "style", "style_scale": 0.0},
        {"kind": "style", "style_scale": 9.0},
        {"kind": "style", "style_colour": 1.5},
        {"kind": "spectral", "spectrum": "slope", "band_low": 0.6, "band_high": 0.5},
        {"kind": "spectral", "spectrum": "slope", "band_high": 1.2},
    ],
)
def test_bad_values_are_refused(props):
    def fail(message):
        raise ValueError(message)

    with pytest.raises(ValueError):
        _validate_train(TrainSpec(objectives=[Objective(id="a", asset="x", **props)]), fail)

