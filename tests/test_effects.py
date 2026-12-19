"""What every effect promises, over the registry; the per-effect behaviour is in test_effects_<group>.py."""

import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cppn_studio.document.model import Transform
from cppn_studio.effects import registry
from cppn_studio.effects.base import GROUPS, Space, reach_of, resolve
from cppn_studio.net.coords import Region

from effect_helpers import KINDS, defaults, ref_image, space_for

FIXTURE = Path(__file__).parent / "fixtures" / "effect_space.json"
# adjustments change nothing until a setting moves (test_effect_defaults)
ADJUSTMENTS = ("brightness_contrast", "colour_balance", "levels", "hue_saturation", "tone_curve")
TRAINS = [k for k in KINDS if registry.effects()[k].SPEC.training != "skip"]
# local effects read no neighbours; unbounded reach has nothing to bound
BOUNDED = [k for k in KINDS if not registry.effects()[k].SPEC.local
           and not math.isinf(reach_of(registry.effects()[k].REACH, defaults(registry.effects()[k])))]
# the icons made for the 14 px grid of the newer effects
SCALED_ICON = [k for k in KINDS if k not in ("hue_saturation", "invert", "threshold", "tone_curve")]

# kind: (group, training, local). Every effect's place in the registry.
MARKS = {
    "blur": ("Blur", "exact", False), "painterly": ("Blur", "soft", False), "sharpen": ("Blur", "exact", False),
    "brightness_contrast": ("Colour", "exact", True), "colormap": ("Colour", "exact", True),
    "colour_balance": ("Colour", "exact", True), "dither": ("Colour", "skip", True),
    "gradient_map": ("Colour", "exact", True), "hue_saturation": ("Colour", "exact", True),
    "invert": ("Colour", "exact", True), "levels": ("Colour", "exact", True),
    "posterize": ("Colour", "soft", True), "tone_curve": ("Colour", "exact", True),
    "vignette": ("Colour", "exact", True),
    "choke": ("Alpha", "exact", False), "colour_to_alpha": ("Alpha", "exact", True), "opacity": ("Alpha", "exact", True),
    "chromatic_aberration": ("Stylise", "exact", False), "grain": ("Stylise", "exact", True),
    "halftone": ("Stylise", "soft", False), "pixelate": ("Stylise", "exact", False),
    "drop_shadow": ("Shape", "exact", False), "fill": ("Shape", "exact", True),
    "glow": ("Shape", "exact", False), "outline": ("Shape", "exact", False),
    "edges": ("Edges", "exact", False), "emboss": ("Edges", "exact", False),
    "mirror": ("Distort", "exact", False), "polar": ("Distort", "exact", False),
    "repeat": ("Distort", "exact", False), "ripple": ("Distort", "exact", False), "twirl": ("Distort", "exact", False),
    "threshold": ("Tone", "soft", True),
}
WARPS = ("mirror", "polar", "repeat", "ripple", "twirl")

# Settings at which an effect leaves the picture as it was.
IDENTITY = [
    ("blur", {"radius": 0.0}), ("sharpen", {"amount": 0.0}), ("twirl", {"angle": 0.0}),
    ("ripple", {"amount": 0.0, "shape": "Waves"}), ("ripple", {"amount": 0.0, "shape": "Rings"}),
    ("glow", {"strength": 0.0}), ("glow", {"threshold": 1.0}),
    ("gradient_map", {"amount": 0.0}), ("grain", {"amount": 0.0}), ("vignette", {"amount": 0.0}),
    ("colormap", {"amount": 0.0}), ("opacity", {"amount": 1.0}),
    ("brightness_contrast", {"brightness": 0.0, "contrast": 0.0}),
    ("colour_balance", {"shadows": "#808080", "midtones": "#808080", "highlights": "#808080"}),
    ("levels", {"black": 0.0, "white": 1.0, "midtones": 1.0}),
]
# Effects that never turn a transparent pixel into a visible one.
KEEPS_TRANSPARENCY = ("brightness_contrast", "colour_balance", "opacity", "fill")


def _noise(h=24, w=32, seed=5):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(h, w, 4, generator=g)
    x[..., :3] *= x[..., 3:]
    return x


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


@pytest.mark.parametrize("kind", SCALED_ICON)
def test_icon_is_the_scaled_group(kind):
    svg = (registry.folder_of(kind) / "icon.svg").read_text()
    assert 'stroke-width="1.6"' in svg and 'transform="scale(0.875)"' in svg


def test_every_effect_is_in_the_marks_table():
    assert set(MARKS) == set(KINDS)


@pytest.mark.parametrize("kind", KINDS)
def test_group_and_marks(kind):
    mod = registry.effects()[kind]
    assert (mod.SPEC.group, mod.SPEC.training, mod.SPEC.local) == MARKS[kind]
    assert (mod.REACH == 0) == mod.SPEC.local
    assert registry.is_warp(kind) == (kind in WARPS)
    if kind in ("mirror", "polar", "repeat"):
        assert mod.REACH == "inf"


def test_stroke_is_the_label_of_outline():
    assert registry.effects()["outline"].SPEC.label == "Stroke"  # the kind stays "outline", so saved projects still open


def test_shape_group_sits_after_alpha():
    assert GROUPS.index("Shape") == GROUPS.index("Alpha") + 1


def test_colour_group_has_effects_named_before_dither():
    colour = sorted(s.SPEC.label for s in registry.effects().values() if s.SPEC.group == "Colour")
    assert colour.index("Dither") >= 2


@pytest.mark.parametrize("kind,params", IDENTITY, ids=[f"{k}-{'-'.join(map(str, p.values()))[:24]}" for k, p in IDENTITY])
def test_neutral_settings_leave_the_picture_alone(kind, params):
    x = ref_image()
    mod = registry.effects()[kind]
    out = mod.apply(x, resolve(mod.SPEC, params, space_for()))
    assert (out - x).abs().max() < 1e-5


@pytest.mark.parametrize("kind", KEEPS_TRANSPARENCY)
def test_transparent_stays_transparent(kind):
    x = _noise()
    x[:8] = 0
    mod = registry.effects()[kind]
    out = mod.apply(x, resolve(mod.SPEC, {}, space_for(32, 24)))
    assert torch.all(out[:8] == 0)
    assert torch.all(out[..., :3] <= out[..., 3:] + 1e-6)  # still premultiplied


@pytest.mark.parametrize("kind", [k for k in KINDS if k not in ADJUSTMENTS])
def test_defaults_change_something(kind):
    mod = registry.effects()[kind]
    x = ref_image()
    base = space_for()
    # the 64x48 test picture is far smaller than a real canvas: scale sizes up so sharpen's small default radius still shows
    scale = 4.0 if kind == "sharpen" else 1.0
    # the test picture has no near-white pixels, so colour-to-alpha's default colour (white) would find nothing: aim it at the square
    overrides = {"colour_to_alpha": {"colour": "#1999cc"}}.get(kind, {})
    p = resolve(mod.SPEC, overrides, Space(base.region, Transform(scale=scale)))
    assert (mod.apply(x, p) - x).abs().max() > 1 / 255


@pytest.mark.parametrize("kind", TRAINS)
def test_gradients_flow(kind):
    mod = registry.effects()[kind]
    x = ref_image().requires_grad_(True)
    mod.apply(x, resolve(mod.SPEC, {}, space_for()), soft=True).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", BOUNDED)
def test_reach_covers(kind):
    mod = registry.effects()[kind]
    reach = reach_of(mod.REACH, defaults(mod))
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


def test_catalogue_is_built_once():
    """The server sends it again on every preset save or delete: no rereading of every effect's files."""
    assert registry.catalogue() is registry.catalogue()
