import pytest
import torch

from cppn_studio.composite.blend import BLEND_FUNCS, lum
from cppn_studio.document.model import BLEND_MODE_NAMES


def _b(mode, cb, cs):
    return BLEND_FUNCS[mode](torch.full((1, 3), cb), torch.full((1, 3), cs))[0, 0].item()


def test_every_named_mode_is_implemented():
    assert set(BLEND_FUNCS) == set(BLEND_MODE_NAMES)


def test_lum_weights():
    assert lum(torch.tensor([[1.0, 0.0, 0.0]])).item() == pytest.approx(0.3)
    assert lum(torch.tensor([[0.0, 1.0, 0.0]])).item() == pytest.approx(0.59)
    assert lum(torch.tensor([[0.0, 0.0, 1.0]])).item() == pytest.approx(0.11)
    assert lum(torch.rand(4, 5, 3)).shape == (4, 5, 1)


@pytest.mark.parametrize(
    "mode, cb, cs, expected",
    [
        ("normal", 0.2, 0.7, 0.7),
        ("multiply", 0.5, 0.5, 0.25),
        ("screen", 0.5, 0.5, 0.75),
        ("overlay", 0.25, 0.5, 0.25),
        ("overlay", 0.75, 0.5, 0.75),
        ("hard_light", 0.25, 0.75, 0.625),
        ("hard_light", 0.5, 0.25, 0.25),
        ("soft_light", 0.5, 0.5, 0.5),
        ("soft_light", 0.5, 0.25, 0.375),
        ("soft_light", 0.16, 0.75, 0.16 + 0.5 * (((16 * 0.16 - 12) * 0.16 + 4) * 0.16 - 0.16)),
        ("soft_light", 0.64, 0.75, 0.64 + 0.5 * (0.8 - 0.64)),
        ("add", 0.7, 0.6, 1.0),
        ("add", 0.2, 0.3, 0.5),
        ("subtract", 0.7, 0.2, 0.5),
        ("subtract", 0.2, 0.7, 0.0),
        ("difference", 0.2, 0.7, 0.5),
        ("darken", 0.2, 0.7, 0.2),
        ("lighten", 0.2, 0.7, 0.7),
        ("color_dodge", 0.5, 0.5, 1.0),
        ("color_dodge", 0.25, 0.5, 0.5),
        ("color_dodge", 0.0, 1.0, 0.0),
        ("color_dodge", 0.5, 1.0, 1.0),
        ("color_burn", 0.5, 0.5, 0.0),
        ("color_burn", 0.75, 0.5, 0.5),
        ("color_burn", 1.0, 0.0, 1.0),
        ("color_burn", 0.5, 0.0, 0.0),
    ],
)
def test_separable_modes(mode, cb, cs, expected):
    assert _b(mode, cb, cs) == pytest.approx(expected, abs=1e-6)


def test_luminosity_takes_lum_from_source_and_colour_from_backdrop():
    cb = torch.tensor([[0.6, 0.3, 0.2]])
    cs = torch.tensor([[0.4, 0.4, 0.4]])
    out = BLEND_FUNCS["luminosity"](cb, cs)
    assert lum(out).item() == pytest.approx(lum(cs).item(), abs=1e-5)
    assert out[0, 0] > out[0, 1] > out[0, 2]


def test_color_is_the_mirror_of_luminosity():
    cb, cs = torch.rand(50, 3, generator=torch.Generator().manual_seed(0)), torch.rand(50, 3, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(BLEND_FUNCS["color"](cb, cs), BLEND_FUNCS["luminosity"](cs, cb), atol=1e-6)


def test_hue_of_a_grey_source_gives_a_grey_with_backdrop_lum():
    cb = torch.tensor([[0.6, 0.3, 0.2]])
    out = BLEND_FUNCS["hue"](cb, torch.tensor([[0.5, 0.5, 0.5]]))
    assert out.max() - out.min() <= 1e-6
    assert lum(out).item() == pytest.approx(lum(cb).item(), abs=1e-5)


def test_saturation_of_a_grey_source_desaturates_the_backdrop():
    cb = torch.tensor([[0.6, 0.3, 0.2]])
    out = BLEND_FUNCS["saturation"](cb, torch.tensor([[0.5, 0.5, 0.5]]))
    assert out.max() - out.min() <= 1e-6
    assert lum(out).item() == pytest.approx(lum(cb).item(), abs=1e-5)


def test_hue_keeps_backdrop_saturation_and_lum():
    cb = torch.tensor([[0.2, 0.5, 0.4]])
    cs = torch.tensor([[0.9, 0.1, 0.1]])
    out = BLEND_FUNCS["hue"](cb, cs)
    assert lum(out).item() == pytest.approx(lum(cb).item(), abs=1e-5)
    assert (out.max() - out.min()).item() == pytest.approx(0.3, abs=1e-5)
    assert out[0, 0] == out.max()


def test_no_mode_produces_nan_or_out_of_range():
    g = torch.Generator().manual_seed(0)
    cb, cs = torch.rand(2000, 3, generator=g), torch.rand(2000, 3, generator=g)
    cb[:200] = 0.0
    cs[100:300] = 1.0
    cb[300:400] = 1.0
    cs[350:450] = 0.0
    for name, fn in BLEND_FUNCS.items():
        out = fn(cb, cs)
        assert out.shape == cb.shape, name
        assert not torch.isnan(out).any(), name
        assert out.min() >= -1e-6 and out.max() <= 1 + 1e-6, name


def test_blend_works_on_image_shaped_tensors():
    cb, cs = torch.rand(4, 5, 3), torch.rand(4, 5, 3)
    for fn in BLEND_FUNCS.values():
        assert fn(cb, cs).shape == (4, 5, 3)
