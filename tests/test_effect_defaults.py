"""Effect specs as the UI shows them: units, help, icons, neutral defaults and picker previews."""

import json
import re
from pathlib import Path

import pytest
import torch

from cppn_studio.document.model import Canvas, Document, Effect, ImageLayer, Transform, new_id
from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.effects import registry
from cppn_studio.effects.base import Space, check_params, resolve

from effect_helpers import ref_image, space_for

KINDS = sorted(registry.effects())
# adjustments: added, they change nothing until a setting is moved (like adjustment layers elsewhere)
NEUTRAL = ("brightness_contrast", "colour_balance", "levels", "hue_saturation", "tone_curve")
ICONS = Path(__file__).parents[1] / "frontend" / "src" / "effects" / "icons.tsx"


def _params():
    for kind in KINDS:
        for p in registry.effects()[kind].SPEC.params:
            yield kind, p


def test_help_never_speaks_of_radians_and_every_turn_shows_in_degrees():
    for kind, p in _params():
        assert "radian" not in p.help.lower(), (kind, p.name)
        assert "6.28" not in p.help, (kind, p.name)
    twirl = {p.name: p for p in registry.effects()["twirl"].SPEC.params}
    assert twirl["angle"].unit == "turn"


def test_a_turn_is_not_a_direction_so_the_layer_rotation_leaves_it():
    spec = registry.effects()["twirl"].SPEC
    rotated = Space(space_for().region, Transform(rotation=0.7))
    assert resolve(spec, {"angle": 1.0}, rotated)["angle"] == pytest.approx(1.0)


def test_help_does_not_repeat_the_short_side():
    for kind, p in _params():
        assert "short side" not in p.help, (kind, p.name)


def test_param_icons_are_ui_icons():
    names = set(re.findall(r"^\s+(\w+):", ICONS.read_text(encoding="utf-8"), re.M))
    for kind, p in _params():
        assert p.icon is None or p.icon in names, (kind, p.name, p.icon)
    assert all("icon" in q for c in registry.catalogue() for q in c["params"])


def test_every_effect_has_its_own_icon():
    svgs = {kind: (registry.folder_of(kind) / "icon.svg").read_text(encoding="utf-8") for kind in KINDS}
    assert len(set(svgs.values())) == len(svgs)
    droplet = svgs["blur"]
    assert "C3.5 7" not in svgs["choke"] and "4 4 0 0 1-8 0" not in svgs["colour_to_alpha"] and droplet


@pytest.mark.parametrize("kind", NEUTRAL)
def test_adjustments_change_nothing_at_their_defaults(kind):
    mod = registry.effects()[kind]
    x = ref_image()
    out = mod.apply(x, resolve(mod.SPEC, {}, space_for()))
    assert (out - x).abs().max() < 1e-4


@pytest.mark.parametrize("kind", KINDS)
def test_preview_settings_are_valid_and_show_the_effect(kind):
    mod = registry.effects()[kind]
    preview = mod.SPEC.preview
    assert check_params(mod.SPEC, preview) == preview
    assert set(preview) <= {p.name for p in mod.SPEC.params}
    x = ref_image()
    overrides = {"colour_to_alpha": {"colour": "#1999cc"}}.get(kind, {})
    out = mod.apply(x, resolve(mod.SPEC, {**preview, **overrides}, space_for()))
    assert (out - x).abs().max() > 4 / 255
    cat = {c["kind"]: c for c in registry.catalogue()}
    assert cat[kind]["preview"] == json.loads(json.dumps(preview))


def test_edges_shows_lines_on_a_smooth_layer_at_its_defaults():
    mod = registry.effects()["edges"]
    h = w = 160
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    smooth = torch.stack([0.5 + 0.5 * torch.sin(3 * xs), 0.5 + 0.5 * torch.cos(2 * ys), 0.5 + 0.3 * xs * ys, torch.ones_like(xs)], -1)
    out = mod.apply(smooth, resolve(mod.SPEC, {}, space_for(w, h)))
    assert out[..., 3].mean() > 0.95  # the layer under its lines, not a near-empty picture of faint lines


def _old_doc(effects: list[dict]) -> str:
    layer = ImageLayer(id=new_id(), name="photo", asset="img1")
    data = json.loads(doc_to_json(Document(canvas=Canvas(100, 100), layers=[layer])))
    data["schema"] = 5
    data["layers"][0]["effects"] = effects
    return json.dumps(data)


def test_old_documents_keep_the_defaults_they_were_made_with():
    old = [
        {"id": "a", "kind": "levels", "enabled": True, "params": {"white": 0.8}},
        {"id": "b", "kind": "brightness_contrast", "enabled": True, "params": {}},
        {"id": "c", "kind": "colour_balance", "enabled": True, "params": {"midtones": "#808080"}},
        {"id": "d", "kind": "hue_saturation", "enabled": True, "params": {"hue": 20.0}},
        {"id": "e", "kind": "tone_curve", "enabled": True, "params": {}},
        {"id": "f", "kind": "edges", "enabled": True, "params": {}},
        {"id": "g", "kind": "blur", "enabled": True, "params": {}},
    ]
    doc = doc_from_json(_old_doc(old))
    p = {e.id: e.params for e in doc.layers[0].effects}
    assert p["a"] == {"black": 0.08, "white": 0.8, "midtones": 1.3}
    assert p["b"] == {"brightness": 0.15, "contrast": 0.35}
    assert p["c"] == {"shadows": "#6680b3", "midtones": "#808080", "highlights": "#b39966"}
    assert p["d"] == {"hue": 20.0, "saturation": 0.5}
    assert p["e"]["curves"]["all"]["points"][1][:2] == [0.25, 0.18]
    assert p["f"] == {"keep": "lines"}
    assert p["g"] == {}
    # saved again and opened, nothing more changes
    again = doc_from_json(doc_to_json(doc))
    assert [e.params for e in again.layers[0].effects] == [e.params for e in doc.layers[0].effects]


def test_new_documents_take_the_new_defaults():
    layer = ImageLayer(id=new_id(), name="photo", asset="img1", effects=[Effect(id="a", kind="levels", params={})])
    doc = doc_from_json(doc_to_json(Document(canvas=Canvas(100, 100), layers=[layer])))
    assert doc.layers[0].effects[0].params == {}
