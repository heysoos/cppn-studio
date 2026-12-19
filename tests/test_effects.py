import json
import math
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, reach_of, resolve
from cppn_studio.net.coords import Region

KINDS = sorted(registry.effects())
FIXTURE = Path(__file__).parent / "fixtures" / "effect_space.json"


def ref_image() -> torch.Tensor:
    """64x48 premultiplied RGBA: a soft disc, a hard square, a gradient and transparency."""
    h, w = 48, 64
    yy, xx = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    img = torch.zeros(h, w, 4)
    d = ((xx - 16) ** 2 + (yy - 16) ** 2).sqrt()
    a = (1 - d / 10).clamp(0, 1)
    img[..., 0] += a * 0.9
    img[..., 1] += a * 0.3
    img[..., 3] += a
    img[8:24, 36:52] = torch.tensor([0.1, 0.6, 0.8, 1.0])
    g = (torch.arange(w).float() / (w - 1)) * 0.8 + 0.1
    img[30:44, :, 0] = g * 0.5
    img[30:44, :, 1] = g * 0.7
    img[30:44, :, 2] = g
    img[30:44, :, 3] = g
    return img.clamp(0, 1)


def space_for(w=64, h=48):
    aspect = w / h
    return Space(Region(-aspect, -1.0, aspect, 1.0, w, h), Transform())


def defaults(mod):
    return {p.name: p.default for p in mod.SPEC.params}


@pytest.mark.parametrize("kind", KINDS)
def test_spec_complete(kind):
    mod = registry.effects()[kind]
    s = mod.SPEC
    assert s.kind == kind and s.label and s.group and s.help and s.params
    for text in [s.help] + [p.help for p in s.params]:
        assert 0 < len(text) <= 120 and text[0].isupper() and text.endswith(".")
    note = s.training_note
    if s.training == "exact":
        assert note == ""
    else:
        assert 0 < len(note) <= 120 and note[0].isupper() and note.endswith(".")
    for p in s.params:
        assert p.label and p.help
        if p.min is not None and p.max is not None:
            assert p.min <= p.default <= p.max
        if p.kind == "choice":
            assert p.default in p.choices
    d = registry.folder_of(kind)
    assert (d / "effect.glsl").read_text().strip()
    svg = (d / "icon.svg").read_text()
    assert 'viewBox="0 0 14 14"' in svg and "#" not in svg


@pytest.mark.parametrize("kind", KINDS)
def test_defaults_change_something(kind):
    mod = registry.effects()[kind]
    if kind in ("brightness_contrast", "colour_balance", "levels", "hue_saturation", "tone_curve"):
        pytest.skip("an adjustment: no change until a setting moves (test_effect_defaults)")
    x = ref_image()
    base = space_for()
    # the 64x48 test picture is far smaller than a real canvas: scale sizes up so sharpen's small default radius still shows
    scale = 4.0 if kind == "sharpen" else 1.0
    # the test picture has no near-white pixels, so colour-to-alpha's default colour (white) would find nothing: aim it at the square
    overrides = {"colour_to_alpha": {"colour": "#1999cc"}}.get(kind, {})
    p = resolve(mod.SPEC, overrides, Space(base.region, Transform(scale=scale)))
    assert (mod.apply(x, p) - x).abs().max() > 1 / 255


@pytest.mark.parametrize("kind", KINDS)
def test_gradients_flow(kind):
    mod = registry.effects()[kind]
    if mod.SPEC.training == "skip":
        pytest.skip("not used in training")
    x = ref_image().requires_grad_(True)
    mod.apply(x, resolve(mod.SPEC, {}, space_for()), soft=True).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", KINDS)
def test_reach_covers(kind):
    mod = registry.effects()[kind]
    reach = reach_of(mod.REACH, defaults(mod))
    if mod.SPEC.local or math.isinf(reach):
        pytest.skip("local or unbounded")
    space = space_for(96, 96)
    p = resolve(mod.SPEC, {}, space)
    base = torch.rand(96, 96, 4) * 0.5
    base[..., :3] *= base[..., 3:]
    bumped = base.clone()
    bumped[48, 48] = torch.tensor([0.5, 0.5, 0.5, 1.0])
    diff = (mod.apply(base, p) - mod.apply(bumped, p)).abs().amax(-1)
    ys, xs = torch.nonzero(diff > 1e-6, as_tuple=True)
    far = torch.maximum((ys - 48).abs(), (xs - 48).abs()).max().item()
    assert far <= math.ceil(space.px(reach)) + 1


@pytest.mark.parametrize("kind", KINDS)
def test_output_premultiplied(kind):
    mod = registry.effects()[kind]
    out = mod.apply(ref_image(), resolve(mod.SPEC, {}, space_for()))
    assert out.shape == (48, 64, 4)
    assert out.min() >= -1e-6 and out.max() <= 1 + 1e-6
    assert (out[..., :3] <= out[..., 3:] + 1e-5).all()


def test_space_fixture():
    cases = json.loads(FIXTURE.read_text())
    assert len(cases) >= 4
    for c in cases:
        space = Space(Region(**c["region"]), Transform(**c["transform"]), c.get("short", 2.0))
        want = c["expect"]
        assert space.px(c["size"]) == pytest.approx(want["px"], abs=1e-6)
        assert space.point(tuple(c["point"])) == pytest.approx(tuple(want["point_px"]), abs=1e-6)
        assert space.angle(c["angle"]) == pytest.approx(want["angle_px"], abs=1e-9)


def test_sizes_are_shares_of_the_short_side():
    from cppn_studio.document.model import Canvas
    from cppn_studio.effects.base import short_side
    from cppn_studio.net.coords import canvas_region

    for canvas in (Canvas(100, 200), Canvas(200, 100), Canvas(150, 150)):
        space = Space(canvas_region(canvas), Transform(), short_side(canvas))
        assert space.px(0.5) == pytest.approx(min(canvas.width_px, canvas.height_px) / 2)


def test_registry_apply_stack_and_reach():
    fx = lambda kind, on=True, **params: SimpleNamespace(kind=kind, enabled=on, params=params)
    x = ref_image()
    space = space_for()
    assert torch.equal(registry.apply_stack(x, [fx("blur", on=False)], space), x)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = registry.apply_stack(x, [fx("nope"), fx("nope")], space)
    assert torch.equal(out, x) and len(w) == 1
    assert (registry.apply_stack(x, [fx("blur")], space) - x).abs().max() > 1 / 255
    assert registry.stack_reach([fx("blur", radius=0.02), fx("blur", on=False, radius=1)]) == pytest.approx(0.06)


def test_catalogue():
    cat = {c["kind"]: c for c in registry.catalogue()}
    b = cat["blur"]
    assert b["group"] == "Blur" and b["reach"] == {"param": "radius", "factor": 3}
    assert len(b["passes"]) == 2 and all(p.startswith("#version 300 es") for p in b["passes"])
    assert b["training_note"] == "" and "<svg" in b["icon"] and b["example"] is False and b["params"][0]["name"] == "radius"


def test_resolve_converts():
    from cppn_studio.effects.base import EffectSpec, Param

    spec = EffectSpec(
        "x", "X", "Tone", "Help.",
        (
            Param("a", "amount", "A", "H.", 0.5, 0.0, 1.0),
            Param("c", "choice", "C", "H.", "b", choices=("a", "b")),
            Param("col", "colour", "Col", "H.", "#ff8000"),
            Param("f", "flag", "F", "H.", True),
        ),
        "exact", True, "split",
    )
    r = resolve(spec, {"a": 5, "c": "a"}, space_for())
    assert r["a"] == 1.0 and r["c"] == 0 and r["f"] is True
    assert r["col"] == pytest.approx((1.0, 128 / 255, 0.0))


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


def test_blur_zero_is_identity():
    mod = registry.effects()["blur"]
    x = ref_image()
    assert torch.equal(mod.apply(x, {"radius": 0.0}), x)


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


def test_catalogue_is_built_once():
    """The server sends it again on every preset save or delete: no rereading of every effect's files."""
    assert registry.catalogue() is registry.catalogue()
